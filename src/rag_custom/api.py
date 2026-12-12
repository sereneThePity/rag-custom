from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Annotated, Any, Callable, Literal, cast

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from pydantic import BaseModel, Field, field_validator

from rag_custom.cli import (
    REFUSAL_MESSAGE,
    answer_question,
    build_llm,
    build_vectorstore,
)
from rag_custom.ingestion import ingest_documents
from rag_custom.observability import RunTimingRecorder
from rag_custom.prompt_config import PromptConfig, load_prompt_config
from rag_custom.retrieval import BM25_CORPUS_FILE, BM25Index, get_reranker
from rag_custom.settings import TIMINGS_CSV, Settings, load_settings

RuntimeInitializer = Callable[[], "RagRuntime"]
OPERATION_LOCK = RLock()
FILENAME_PATTERN = re.compile(r"[^A-Za-z0-9._ -]+")
log = logging.getLogger("rag")


@dataclass(frozen=True)
class RagRuntime:
    settings: Settings
    prompts: PromptConfig | None
    vectorstore: Any | None
    llm: Any | None
    reranker: Any | None
    ready: bool
    unavailable_reason: str | None = None


class QueryRequest(BaseModel):
    question: Annotated[str, Field(min_length=1, max_length=2000)]

    @field_validator("question")
    @classmethod
    def question_must_contain_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class QueryResponse(BaseModel):
    answer: str
    outcome: Literal["answered", "refused"]
    run_id: str


class ReadinessResponse(BaseModel):
    ready: bool
    reason: str | None = None


class DocumentSummary(BaseModel):
    name: str
    size_bytes: int


class DocumentsResponse(BaseModel):
    documents: list[DocumentSummary]


class IngestionResponse(BaseModel):
    uploaded_files: list[str]
    raw_documents: int
    chunks: int
    skipped_documents: int
    collection: str
    ready: bool


def initialize_runtime() -> RagRuntime:
    settings = load_settings()
    try:
        api_key = settings.require_api_key()
        prompts = load_prompt_config()
        if not (settings.chroma_dir / "chroma.sqlite3").is_file():
            raise RuntimeError("Chroma database is unavailable; ingest documents first.")
        if not (settings.chroma_dir / BM25_CORPUS_FILE).is_file():
            raise RuntimeError("BM25 corpus is unavailable; ingest documents first.")
        bm25 = BM25Index.load(settings.chroma_dir)
        if bm25 is None or not bm25.documents:
            raise RuntimeError("The knowledge base is empty; upload a document first.")

        reranker = get_reranker()
        if reranker is not None:
            warmup = getattr(reranker, "warmup", None)
            if warmup is not None:
                warmup()

        return RagRuntime(
            settings=settings,
            prompts=prompts,
            vectorstore=build_vectorstore(api_key),
            llm=build_llm(api_key),
            reranker=reranker,
            ready=True,
        )
    except Exception as exc:
        return RagRuntime(
            settings=settings,
            prompts=None,
            vectorstore=None,
            llm=None,
            reranker=None,
            ready=False,
            unavailable_reason=f"{type(exc).__name__}: {exc}",
        )


def _safe_filename(original: str) -> str:
    candidate = Path(original.replace("\\", "/")).name
    candidate = FILENAME_PATTERN.sub("_", candidate).strip(" .")
    if not candidate or candidate in {".", ".."}:
        raise HTTPException(status_code=400, detail="A valid filename is required.")
    return candidate


def _save_uploads(files: list[UploadFile], settings: Settings) -> list[str]:
    if not files:
        raise HTTPException(status_code=400, detail="At least one document is required.")
    if len(files) > settings.upload_max_files:
        raise HTTPException(
            status_code=413,
            detail=f"At most {settings.upload_max_files} files may be uploaded at once.",
        )

    settings.docs_dir.mkdir(parents=True, exist_ok=True)
    staging = settings.docs_dir / f".incoming-{uuid.uuid4().hex}"
    staging.mkdir()
    staged: list[tuple[Path, Path]] = []
    saved_names: set[str] = set()
    try:
        for upload in files:
            original = upload.filename or ""
            filename = _safe_filename(original)
            suffix = Path(filename).suffix.lower()
            if suffix not in settings.allowed_document_suffixes:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type: {suffix or '(none)' }.",
                )
            if filename.casefold() in saved_names:
                raise HTTPException(
                    status_code=409, detail=f"Duplicate filename in upload: {filename}."
                )
            saved_names.add(filename.casefold())

            staged_path = staging / filename
            size = 0
            with staged_path.open("wb") as output:
                while True:
                    chunk = upload.file.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > settings.upload_max_file_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=(
                                f"{filename} exceeds the "
                                f"{settings.upload_max_file_bytes // (1024 * 1024)} MiB limit."
                            ),
                        )
                    output.write(chunk)
            staged.append((staged_path, settings.docs_dir / filename))

        for staged_path, destination in staged:
            os.replace(staged_path, destination)
        return [destination.name for _, destination in staged]
    finally:
        for upload in files:
            upload.file.close()
        shutil.rmtree(staging, ignore_errors=True)


def _document_path(name: str, settings: Settings) -> Path:
    root = settings.docs_dir.resolve()
    path = (settings.docs_dir / name).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Document not found.") from exc
    if not path.is_file() or path.suffix.lower() not in settings.allowed_document_suffixes:
        raise HTTPException(status_code=404, detail="Document not found.")
    return path


def _save_replacement(path: Path, upload: UploadFile, settings: Settings) -> None:
    original = upload.filename or ""
    suffix = Path(original).suffix.lower()
    if suffix not in settings.allowed_document_suffixes:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix or '(none)' }.")
    if suffix != path.suffix.lower():
        raise HTTPException(status_code=400, detail="Replacement must use the same file type.")

    staging = path.parent / f".replacement-{uuid.uuid4().hex}"
    size = 0
    try:
        with staging.open("wb") as output:
            while True:
                chunk = upload.file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > settings.upload_max_file_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "Replacement exceeds the "
                            f"{settings.upload_max_file_bytes // (1024 * 1024)} MiB limit."
                        ),
                    )
                output.write(chunk)
        os.replace(staging, path)
    finally:
        upload.file.close()
        staging.unlink(missing_ok=True)


def create_app(initializer: RuntimeInitializer = initialize_runtime) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.rag = initializer()
        yield

    application = FastAPI(
        title="RAG Custom API",
        version="0.1.0",
        lifespan=lifespan,
    )

    @application.get("/health", tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get(
        "/ready",
        response_model=ReadinessResponse,
        responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ReadinessResponse}},
        tags=["system"],
    )
    def readiness(request: Request) -> ReadinessResponse:
        runtime = cast(RagRuntime, request.app.state.rag)
        result = ReadinessResponse(
            ready=runtime.ready,
            reason=runtime.unavailable_reason,
        )
        if not runtime.ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=result.model_dump(),
            )
        return result

    @application.post("/query", response_model=QueryResponse, tags=["rag"])
    def query(payload: QueryRequest, request: Request) -> QueryResponse:
        with OPERATION_LOCK:
            runtime = cast(RagRuntime, request.app.state.rag)
            if not runtime.ready:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="RAG service is not ready.",
                )

            assert runtime.prompts is not None
            assert runtime.vectorstore is not None
            assert runtime.llm is not None

            timings = RunTimingRecorder(
                TIMINGS_CSV,
                question=payload.question,
                mode="api",
                prompt_version=runtime.prompts.version,
            )
            run_status = "started"
            try:
                with timings.step("answer_question"):
                    answer = answer_question(
                        payload.question,
                        runtime.vectorstore,
                        runtime.llm,
                        runtime.reranker,
                        runtime.prompts,
                        timings,
                    )
                outcome: Literal["answered", "refused"] = (
                    "refused" if answer == REFUSAL_MESSAGE else "answered"
                )
                run_status = outcome
                return QueryResponse(
                    answer=answer,
                    outcome=outcome,
                    run_id=timings.run_id,
                )
            except HTTPException:
                run_status = "error:HTTPException"
                raise
            except Exception as exc:
                run_status = f"error:{type(exc).__name__}"
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="RAG query could not be completed.",
                ) from exc
            finally:
                timings.write(run_status)

    @application.get("/documents", response_model=DocumentsResponse, tags=["documents"])
    def list_documents(request: Request) -> DocumentsResponse:
        runtime = cast(RagRuntime, request.app.state.rag)
        settings = runtime.settings
        documents = []
        if settings.docs_dir.exists():
            for path in sorted(settings.docs_dir.rglob("*")):
                if path.is_file() and path.suffix.lower() in settings.allowed_document_suffixes:
                    documents.append(
                        DocumentSummary(
                            name=path.relative_to(settings.docs_dir).as_posix(),
                            size_bytes=path.stat().st_size,
                        )
                    )
        return DocumentsResponse(documents=documents)

    @application.post("/documents", response_model=IngestionResponse, tags=["documents"])
    def upload_documents(
        request: Request, files: Annotated[list[UploadFile], File(...)]
    ) -> IngestionResponse:
        with OPERATION_LOCK:
            runtime = cast(RagRuntime, request.app.state.rag)
            settings = runtime.settings
            uploaded_files = _save_uploads(files, settings)
            try:
                result = ingest_documents(settings)
                if result.chunks == 0:
                    raise RuntimeError("Ingestion produced no indexable chunks.")
                refreshed = initializer()
                request.app.state.rag = refreshed
            except Exception as exc:
                log.exception("Document ingestion failed")
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Documents were uploaded, but ingestion could not be completed.",
                ) from exc

            return IngestionResponse(
                uploaded_files=uploaded_files,
                raw_documents=result.raw_documents,
                chunks=result.chunks,
                skipped_documents=result.skipped_documents,
                collection=result.collection,
                ready=refreshed.ready,
            )

    @application.put("/documents/{name:path}", response_model=IngestionResponse, tags=["documents"])
    def replace_document(
        name: str,
        request: Request,
        file: Annotated[UploadFile, File(...)],
    ) -> IngestionResponse:
        with OPERATION_LOCK:
            runtime = cast(RagRuntime, request.app.state.rag)
            path = _document_path(name, runtime.settings)
            _save_replacement(path, file, runtime.settings)
            try:
                result = ingest_documents(runtime.settings)
                if result.chunks == 0:
                    raise RuntimeError("Ingestion produced no indexable chunks.")
                refreshed = initializer()
                request.app.state.rag = refreshed
            except Exception as exc:
                log.exception("Document replacement failed")
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Document was replaced, but ingestion could not be completed.",
                ) from exc

            return IngestionResponse(
                uploaded_files=[path.relative_to(runtime.settings.docs_dir).as_posix()],
                raw_documents=result.raw_documents,
                chunks=result.chunks,
                skipped_documents=result.skipped_documents,
                collection=result.collection,
                ready=refreshed.ready,
            )

    @application.delete("/documents/{name:path}", response_model=IngestionResponse, tags=["documents"])
    def delete_document(name: str, request: Request) -> IngestionResponse:
        with OPERATION_LOCK:
            runtime = cast(RagRuntime, request.app.state.rag)
            path = _document_path(name, runtime.settings)
            path.unlink()
            try:
                result = ingest_documents(runtime.settings)
                if result.chunks:
                    refreshed = initializer()
                else:
                    refreshed = RagRuntime(
                        settings=runtime.settings,
                        prompts=None,
                        vectorstore=None,
                        llm=None,
                        reranker=None,
                        ready=False,
                        unavailable_reason="The knowledge base is empty; upload a document first.",
                    )
                request.app.state.rag = refreshed
            except Exception as exc:
                log.exception("Document deletion failed")
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Document was deleted, but ingestion could not be completed.",
                ) from exc

            return IngestionResponse(
                uploaded_files=[],
                raw_documents=result.raw_documents,
                chunks=result.chunks,
                skipped_documents=result.skipped_documents,
                collection=result.collection,
                ready=refreshed.ready,
            )

    return application


app = create_app()


def run_web() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the RAG FastAPI service")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    uvicorn.run(
        "rag_custom.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
