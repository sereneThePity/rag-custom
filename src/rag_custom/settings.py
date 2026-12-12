from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _configured_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if not value:
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


CHROMA_DIR = _configured_path("CHROMA_DIR", PROJECT_ROOT / "chroma_db")
DOCS_DIR = _configured_path("DOCS_DIR", PROJECT_ROOT / "data" / "docs")
TIMINGS_CSV = _configured_path("TIMINGS_CSV", PROJECT_ROOT / "logs" / "run_timings.csv")


def _integer(name: str, default: int, *, minimum: int = 0) -> int:
    value = int(os.getenv(name, str(default)))
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}.")
    return value


def _number(name: str, default: float, *, minimum: float = 0) -> float:
    value = float(os.getenv(name, str(default)))
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and at least {minimum}, got {value}.")
    return value


def _boolean(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"", "0", "false", "no", "off", "none"}


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    openrouter_base_url: str
    chat_model: str
    embedding_model: str
    collection_name: str
    min_rerank_score: float
    min_evidence_chunks: int
    answer_top_k: int
    answer_context_char_limit: int
    llm_timeout: float
    verify_claims: bool
    rerank_enabled: bool
    rerank_model: str
    vector_candidates: int
    bm25_candidates: int
    rerank_candidates: int
    rerank_top_k: int
    hybrid_bm25_weight: float
    hybrid_vector_weight: float
    doc_urls: tuple[str, ...]
    chroma_dir: Path
    docs_dir: Path
    timings_csv: Path
    upload_max_files: int
    upload_max_file_bytes: int
    allowed_document_suffixes: tuple[str, ...]

    def require_api_key(self) -> str:
        if not self.api_key:
            raise RuntimeError("Set OPENROUTER_API_KEY in the .env file.")
        return self.api_key


def load_settings() -> Settings:
    return Settings(
        api_key=os.getenv("OPENROUTER_API_KEY"),
        openrouter_base_url=os.getenv(
            "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
        ),
        chat_model=os.getenv("CHAT_MODEL", "openai/gpt-4o-mini"),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "openai/text-embedding-3-small"
        ),
        collection_name=os.getenv("CHROMA_COLLECTION", "rag_docs"),
        min_rerank_score=_number("MIN_RERANK_SCORE", 0.0),
        min_evidence_chunks=_integer("MIN_EVIDENCE_CHUNKS", 1, minimum=1),
        answer_top_k=_integer("ANSWER_TOP_K", 2, minimum=1),
        answer_context_char_limit=_integer(
            "ANSWER_CONTEXT_CHAR_LIMIT", 6000, minimum=1
        ),
        llm_timeout=_number("LLM_TIMEOUT", 60.0, minimum=0.001),
        verify_claims=_boolean("VERIFY_CLAIMS", True),
        rerank_enabled=_boolean("RERANK_ENABLED", True),
        rerank_model=os.getenv(
            "RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ),
        vector_candidates=_integer("VECTOR_CANDIDATES", 30, minimum=1),
        bm25_candidates=_integer("BM25_CANDIDATES", 30, minimum=1),
        rerank_candidates=_integer("RERANK_CANDIDATES", 40, minimum=1),
        rerank_top_k=_integer("RERANK_TOP_K", 4, minimum=1),
        hybrid_bm25_weight=_number("HYBRID_BM25_WEIGHT", 1.0),
        hybrid_vector_weight=_number("HYBRID_VECTOR_WEIGHT", 1.0),
        doc_urls=tuple(
            url.strip() for url in os.getenv("DOC_URLS", "").split(",") if url.strip()
        ),
        chroma_dir=CHROMA_DIR,
        docs_dir=DOCS_DIR,
        timings_csv=TIMINGS_CSV,
        upload_max_files=_integer("UPLOAD_MAX_FILES", 10, minimum=1),
        upload_max_file_bytes=_integer(
            "UPLOAD_MAX_FILE_BYTES", 25 * 1024 * 1024, minimum=1
        ),
        allowed_document_suffixes=(".pdf", ".md", ".markdown", ".txt"),
    )
