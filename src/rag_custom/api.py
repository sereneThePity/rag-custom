from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any, Callable, Literal, cast

from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, Field, field_validator

from rag_custom.cli import (
    REFUSAL_MESSAGE,
    answer_question,
    build_llm,
    build_vectorstore,
)
from rag_custom.observability import RunTimingRecorder
from rag_custom.prompt_config import PromptConfig, load_prompt_config
from rag_custom.retrieval import BM25_CORPUS_FILE, get_reranker
from rag_custom.settings import CHROMA_DIR, TIMINGS_CSV, Settings, load_settings

RuntimeInitializer = Callable[[], "RagRuntime"]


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


def initialize_runtime() -> RagRuntime:
    settings = load_settings()
    try:
        api_key = settings.require_api_key()
        prompts = load_prompt_config()
        if not (CHROMA_DIR / "chroma.sqlite3").is_file():
            raise RuntimeError("Chroma database is unavailable; run ingest.py first.")
        if not (CHROMA_DIR / BM25_CORPUS_FILE).is_file():
            raise RuntimeError("BM25 corpus is unavailable; run ingest.py first.")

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
