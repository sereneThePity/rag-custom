from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Iterable, Protocol

from langchain_core.documents import Document

from rag_custom.observability import RunTimingRecorder
from rag_custom.settings import load_settings

SETTINGS = load_settings()

BM25_CORPUS_FILE = "bm25_corpus.json"
TOKEN_PATTERN = re.compile(r"\b\w+\b", re.UNICODE)

log = logging.getLogger("rag")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


def chunk_id(document: Document, index: int = 0) -> str:
    existing = document.metadata.get("chunk_id")
    if existing:
        return str(existing)

    source = str(document.metadata.get("source", "unknown"))
    page = str(document.metadata.get("page", ""))
    payload = f"{source}|{page}|{index}|{document.page_content}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


@dataclass
class RetrievedChunk:
    document: Document
    fused_score: float
    rerank_score: float | None = None
    vector_rank: int | None = None
    bm25_rank: int | None = None


@dataclass
class _FusedEntry:
    document: Document
    score: float = 0.0
    vector_rank: int | None = None
    bm25_rank: int | None = None


class SentenceTransformerReranker(Protocol):
    def rerank(self, query: str, documents: list[Document]) -> list[float]: ...


class BM25Index:
    def __init__(self, corpus: list[dict]):
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:
            raise RuntimeError(
                "BM25 support is not installed. Run `uv sync` after installing the project dependencies."
            ) from exc

        self.corpus = corpus
        self.documents = [
            Document(page_content=item["page_content"], metadata=item["metadata"])
            for item in corpus
        ]
        tokenized_corpus = [tokenize(item["page_content"]) for item in corpus]
        self.index = BM25Okapi(tokenized_corpus) if corpus else None
        self.tokenized_corpus = tokenized_corpus

    @classmethod
    def load(cls, directory: Path) -> "BM25Index | None":
        corpus_path = directory / BM25_CORPUS_FILE
        if not corpus_path.exists():
            return None

        with corpus_path.open("r", encoding="utf-8") as handle:
            corpus = json.load(handle)
        return cls(corpus)

    def search(self, query: str, limit: int) -> list[Document]:
        if self.index is None or not self.documents:
            return []

        scores = self.index.get_scores(tokenize(query))
        query_tokens = set(tokenize(query))
        matching_indices = [
            index
            for index, score in enumerate(scores)
            if query_tokens.intersection(self.tokenized_corpus[index]) or score > 0
        ]
        ranked_indices = sorted(
            matching_indices, key=lambda index: scores[index], reverse=True
        )
        return [self.documents[index] for index in ranked_indices[:limit]]


def save_bm25_index(chunks: Iterable[Document], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    corpus = []
    for index, document in enumerate(chunks):
        metadata = dict(document.metadata)
        metadata.setdefault("chunk_id", chunk_id(document, index))
        corpus.append(
            {
                "page_content": document.page_content,
                "metadata": metadata,
            }
        )

    corpus_path = directory / BM25_CORPUS_FILE
    with corpus_path.open("w", encoding="utf-8") as handle:
        json.dump(corpus, handle, ensure_ascii=False)


def reciprocal_rank_fusion(
    result_lists: list[list[Document]],
    weights: list[float] | None = None,
) -> list[tuple[Document, float, int | None, int | None]]:
    if weights is None:
        weights = [1.0] * len(result_lists)

    fused: dict[str, _FusedEntry] = {}
    for list_index, documents in enumerate(result_lists):
        weight = weights[list_index] if list_index < len(weights) else 1.0
        for rank, document in enumerate(documents, start=1):
            key = chunk_id(document, rank - 1)
            entry = fused.setdefault(key, _FusedEntry(document=document))
            entry.score += weight / (60.0 + rank)
            if list_index == 0:
                entry.vector_rank = rank
            elif list_index == 1:
                entry.bm25_rank = rank

    ranked = sorted(fused.values(), key=lambda entry: entry.score, reverse=True)
    return [
        (
            entry.document,
            entry.score,
            entry.vector_rank,
            entry.bm25_rank,
        )
        for entry in ranked
    ]


class LocalSentenceTransformerReranker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._load_lock = Lock()

    def warmup(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "Sentence Transformers is not installed. Run `uv sync`."
                ) from exc
            self._model = CrossEncoder(self.model_name)

    def rerank(self, query: str, documents: list[Document]) -> list[float]:
        if not documents:
            return []
        self.warmup()

        assert self._model is not None
        pairs = [[query, document.page_content] for document in documents]
        scores = self._model.predict(pairs)
        return [float(score) for score in scores]


def get_reranker() -> SentenceTransformerReranker | None:
    if not SETTINGS.rerank_enabled:
        return None
    return LocalSentenceTransformerReranker(SETTINGS.rerank_model)


def hybrid_retrieve(
    query: str,
    vectorstore,
    bm25_directory: Path,
    reranker: SentenceTransformerReranker | None,
    timings: RunTimingRecorder | None = None,
) -> list[RetrievedChunk]:
    vector_limit = SETTINGS.vector_candidates
    bm25_limit = SETTINGS.bm25_candidates
    rerank_limit = SETTINGS.rerank_candidates
    top_k = SETTINGS.rerank_top_k
    bm25_weight = SETTINGS.hybrid_bm25_weight
    vector_weight = SETTINGS.hybrid_vector_weight

    if timings is None:
        timings = RunTimingRecorder(
            Path(os.devnull),
            question=query,
            mode="internal",
        )

    with timings.step("vector_search"):
        vector_results = vectorstore.similarity_search(query, k=vector_limit)

    with timings.step("bm25_load"):
        bm25 = BM25Index.load(bm25_directory)
    with timings.step("bm25_search"):
        bm25_results = bm25.search(query, bm25_limit) if bm25 is not None else []

    with timings.step("reciprocal_rank_fusion"):
        fused = reciprocal_rank_fusion(
            [vector_results, bm25_results],
            weights=[vector_weight, bm25_weight],
        )
        candidates = fused[:rerank_limit]
        documents = [item[0] for item in candidates]

    rerank_scores: list[float] | None = None
    if reranker is not None and documents:
        with timings.step("cross_encoder_reranking"):
            try:
                rerank_scores = [float(score) for score in reranker.rerank(query, documents)]
                if len(rerank_scores) != len(documents):
                    raise ValueError("Reranker returned the wrong number of scores.")
                if not all(math.isfinite(score) for score in rerank_scores):
                    raise ValueError("Reranker returned a non-finite score.")
            except Exception as exc:
                rerank_scores = None
                log.warning("Reranker unavailable; using fused ranking: %s", exc)

    with timings.step("rank_results"):
        retrieved: list[RetrievedChunk] = []
        for index, (document, fused_score, vector_rank, bm25_rank) in enumerate(candidates):
            rerank_score = rerank_scores[index] if rerank_scores is not None else None
            retrieved.append(
                RetrievedChunk(
                    document=document,
                    fused_score=fused_score,
                    rerank_score=rerank_score,
                    vector_rank=vector_rank,
                    bm25_rank=bm25_rank,
                )
            )

        if rerank_scores is not None:
            retrieved.sort(
                key=lambda item: item.rerank_score
                if item.rerank_score is not None
                else float("-inf"),
                reverse=True,
            )

        return retrieved[:top_k]


def format_location(document: Document) -> str:
    source = document.metadata.get("source", "unknown")
    page = document.metadata.get("page")
    return f"{source} (page {page + 1})" if page is not None else str(source)
