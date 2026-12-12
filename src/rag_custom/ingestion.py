from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader, WebBaseLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import SecretStr

from rag_custom.retrieval import chunk_id, save_bm25_index
from rag_custom.settings import PROJECT_ROOT, Settings, load_settings


@dataclass(frozen=True)
class IngestionResult:
    raw_documents: int
    chunks: int
    skipped_documents: int
    collection: str


def _display_source(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def load_raw_docs(settings: Settings) -> tuple[list[Document], int]:
    docs: list[Document] = []
    skipped = 0
    settings.docs_dir.mkdir(parents=True, exist_ok=True)

    for path in settings.docs_dir.rglob("*"):
        if not path.is_file():
            continue

        suffix = path.suffix.lower()
        if suffix not in settings.allowed_document_suffixes:
            continue
        try:
            if suffix == ".pdf":
                loaded = PyPDFLoader(str(path)).load()
            else:
                loaded = TextLoader(str(path), encoding="utf-8").load()
        except Exception:
            skipped += 1
            continue

        source = _display_source(path)
        for document in loaded:
            document.metadata["source"] = source
            document.metadata["file_type"] = suffix.lstrip(".")
        docs.extend(loaded)

    for url in settings.doc_urls:
        try:
            loaded = WebBaseLoader(url).load()
        except Exception:
            skipped += 1
            continue
        for document in loaded:
            document.metadata["source"] = url
            document.metadata["file_type"] = "url"
        docs.extend(loaded)

    return docs, skipped


def get_embeddings(settings: Settings) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=SecretStr(settings.require_api_key()),
        base_url=settings.openrouter_base_url,
    )


def ingest_documents(settings: Settings | None = None) -> IngestionResult:
    settings = settings or load_settings()
    raw_docs, skipped = load_raw_docs(settings)
    if not raw_docs:
        return IngestionResult(0, 0, skipped, settings.collection_name)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2600,
        chunk_overlap=400,
        length_function=len,
    )
    chunks = splitter.split_documents(raw_docs)
    ids = []
    for index, document in enumerate(chunks):
        identifier = chunk_id(document, index)
        document.metadata["chunk_id"] = identifier
        ids.append(identifier)

    embeddings = get_embeddings(settings)
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    existing_store = Chroma(
        collection_name=settings.collection_name,
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_dir),
    )
    try:
        existing_store.delete_collection()
    except Exception as exc:
        raise RuntimeError("Unable to clear the existing Chroma collection.") from exc

    if chunks:
        Chroma.from_documents(
            documents=chunks,
            ids=ids,
            embedding=embeddings,
            collection_name=settings.collection_name,
            persist_directory=str(settings.chroma_dir),
        )
    save_bm25_index(chunks, settings.chroma_dir)
    return IngestionResult(
        raw_documents=len(raw_docs),
        chunks=len(chunks),
        skipped_documents=skipped,
        collection=settings.collection_name,
    )
