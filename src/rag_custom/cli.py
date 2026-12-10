from __future__ import annotations

import argparse
import logging
import sys
from typing import Literal, TypeVar

from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel, Field, SecretStr, field_validator

from rag_custom.observability import RunTimingRecorder
from rag_custom.prompt_config import PromptConfig, load_prompt_config
from rag_custom.retrieval import (
    RetrievedChunk,
    format_location,
    get_reranker,
    hybrid_retrieve,
)
from rag_custom.settings import CHROMA_DIR, TIMINGS_CSV, load_settings

SETTINGS = load_settings()
COLLECTION_NAME = SETTINGS.collection_name
OPENROUTER_BASE_URL = SETTINGS.openrouter_base_url
CHAT_MODEL = SETTINGS.chat_model
EMBEDDING_MODEL = SETTINGS.embedding_model
MIN_RERANK_SCORE = SETTINGS.min_rerank_score
MIN_EVIDENCE_CHUNKS = SETTINGS.min_evidence_chunks
ANSWER_TOP_K = SETTINGS.answer_top_k
ANSWER_CONTEXT_CHAR_LIMIT = SETTINGS.answer_context_char_limit
LLM_TIMEOUT = SETTINGS.llm_timeout
VERIFY_CLAIMS = SETTINGS.verify_claims
REFUSAL_MESSAGE = (
    "I couldn't find enough evidence in the knowledge base to answer this reliably."
)

log = logging.getLogger("rag")
ModelT = TypeVar("ModelT", bound=BaseModel)


class Claim(BaseModel):
    text: str = Field(min_length=1)
    citations: list[str] = Field(min_length=1)

    @field_validator("citations", mode="before")
    @classmethod
    def normalize_citations(cls, value):
        if not isinstance(value, list):
            return value
        return [str(item).strip().strip("[]").removeprefix("CITE:").strip() for item in value]


class GroundedAnswer(BaseModel):
    claims: list[Claim] = Field(default_factory=list)


class ClaimVerdict(BaseModel):
    claim_index: int
    verdict: Literal["supported", "unsupported", "insufficient"]


class EvidenceVerification(BaseModel):
    verdicts: list[ClaimVerdict]


def get_api_key() -> str:
    return SETTINGS.require_api_key()


def build_vectorstore(api_key: str) -> Chroma:
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=SecretStr(api_key),
        base_url=OPENROUTER_BASE_URL,
    )
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )


def build_llm(api_key: str) -> ChatOpenAI:
    return ChatOpenAI(
        model=CHAT_MODEL,
        api_key=SecretStr(api_key),
        base_url=OPENROUTER_BASE_URL,
        temperature=0,
        timeout=LLM_TIMEOUT,
        max_retries=0,
    )


def evidence_gate(results: list[RetrievedChunk], reranker) -> bool:
    if reranker is None:
        return False
    qualifying = [
        result
        for result in results
        if result.rerank_score is not None and result.rerank_score >= MIN_RERANK_SCORE
    ]
    return len(qualifying) >= MIN_EVIDENCE_CHUNKS


def build_evidence(results: list[RetrievedChunk]) -> dict[str, RetrievedChunk]:
    return {str(index): result for index, result in enumerate(results[:ANSWER_TOP_K], start=1)}


def format_citation_context(evidence: dict[str, RetrievedChunk]) -> str:
    blocks = []
    remaining = ANSWER_CONTEXT_CHAR_LIMIT

    for alias, result in evidence.items():
        header = f"[{alias}] Source: {format_location(result.document)}\n"
        separator = "\n\n---\n\n" if blocks else ""
        available = remaining - len(separator) - len(header)
        if available <= 0:
            break

        block = separator + header + result.document.page_content[:available].rstrip()
        blocks.append(block)
        remaining -= len(block)

    return "".join(blocks)


def parse_json_model(response, model_type: type[ModelT]) -> ModelT | None:
    text = response.content if isinstance(response.content, str) else str(response.content)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return None
    try:
        return model_type.model_validate_json(text[start : end + 1])
    except ValueError:
        return None


def timed_invoke(llm: ChatOpenAI, label: str, messages, timings: RunTimingRecorder):
    with timings.step(label):
        return llm.invoke(messages)


def timed_structured_invoke(
    llm: ChatOpenAI,
    model_type: type[ModelT],
    label: str,
    messages,
    timings: RunTimingRecorder,
) -> ModelT:
    structured_llm = llm.with_structured_output(
        model_type,
        method="json_schema",
        strict=True,
        include_raw=True,
    )
    with timings.step(label):
        result = structured_llm.invoke(messages)

    raw_response = result["raw"]
    print(f"\n--- Raw {label} response ---", file=sys.stderr)
    print(raw_response.content, file=sys.stderr)
    print(f"--- End raw {label} response ---", file=sys.stderr)

    if result["parsing_error"] is not None:
        raise ValueError(str(result["parsing_error"]))
    return model_type.model_validate(result["parsed"])


def generate_claims(
    llm: ChatOpenAI,
    question: str,
    context: str,
    prompts: PromptConfig,
    timings: RunTimingRecorder,
) -> GroundedAnswer | None:
    prompt = prompts.claim_generation
    try:
        return timed_structured_invoke(
            llm,
            GroundedAnswer,
            "claim_generation",
            [
                SystemMessage(content=prompt.system),
                HumanMessage(
                    content=prompt.render_human(
                        {"question": question, "context": context}
                    )
                ),
            ],
            timings,
        )
    except ValueError as exc:
        log.warning("Model returned invalid structured claims: %s", exc)
        return None


def verify_claims(
    llm: ChatOpenAI,
    question: str,
    answer: GroundedAnswer,
    evidence: dict[str, RetrievedChunk],
    prompts: PromptConfig,
    timings: RunTimingRecorder,
) -> bool:
    sections = []
    for index, claim in enumerate(answer.claims):
        cited = "\n\n".join(
            f"[{alias}] {evidence[alias].document.page_content}"
            for alias in dict.fromkeys(claim.citations)
        )
        sections.append(f"Claim {index}: {claim.text}\nCited evidence:\n{cited}")

    prompt = prompts.claim_verification
    try:
        verification = timed_structured_invoke(
            llm,
            EvidenceVerification,
            "claim_verification",
            [
                SystemMessage(content=prompt.system),
                HumanMessage(
                    content=prompt.render_human(
                        {"question": question, "claims": "\n\n".join(sections)}
                    )
                ),
            ],
            timings,
        )
    except ValueError as exc:
        log.warning("Verifier returned invalid structured output: %s", exc)
        return False

    verdicts = {item.claim_index: item.verdict for item in verification.verdicts}
    log.info("Verdicts: %s", verdicts)
    return (
        len(verification.verdicts) == len(answer.claims)
        and set(verdicts) == set(range(len(answer.claims)))
        and all(verdict == "supported" for verdict in verdicts.values())
    )


def render_answer(answer: GroundedAnswer, evidence: dict[str, RetrievedChunk]) -> str:
    lines = [
        f"- {claim.text} " + " ".join(f"[{alias}]" for alias in dict.fromkeys(claim.citations))
        for claim in answer.claims
    ]
    cited = dict.fromkeys(alias for claim in answer.claims for alias in claim.citations)
    sources = [f"- [{alias}] {format_location(evidence[alias].document)}" for alias in cited]
    return "\n".join(lines) + "\n\nSources:\n" + "\n".join(sources)


def show_retrieval(
    question: str,
    vectorstore: Chroma,
    reranker,
    timings: RunTimingRecorder,
) -> None:
    results = hybrid_retrieve(question, vectorstore, CHROMA_DIR, reranker, timings)
    for index, result in enumerate(results, start=1):
        rerank = f", rerank={result.rerank_score:.4f}" if result.rerank_score is not None else ""
        print(
            f"\n--- Retrieved chunk {index}: {format_location(result.document)} "
            f"(fused={result.fused_score:.4f}, vector={result.vector_rank}, "
            f"bm25={result.bm25_rank}{rerank}) ---"
        )
        print(result.document.page_content)

    status = "PASSED" if evidence_gate(results, reranker) else "FAILED"
    print(
        f"\nEvidence gate: {status} "
        f"(minimum rerank score: {MIN_RERANK_SCORE:.4f}, minimum chunks: {MIN_EVIDENCE_CHUNKS})"
    )


def answer_question(
    question: str,
    vectorstore: Chroma,
    llm: ChatOpenAI,
    reranker,
    prompts: PromptConfig,
    timings: RunTimingRecorder,
) -> str:
    results = hybrid_retrieve(question, vectorstore, CHROMA_DIR, reranker, timings)
    log.info("Retrieved %d chunk(s) (reranker=%s)", len(results), "on" if reranker else "off")

    with timings.step("evidence_gate"):
        has_evidence = evidence_gate(results, reranker)
    if not has_evidence:
        log.info("Evidence gate failed.")
        return REFUSAL_MESSAGE

    with timings.step("build_citation_context"):
        evidence = build_evidence(results)
        context = format_citation_context(evidence)
    log.info("Answer context: %d chunk(s), %d characters", len(evidence), len(context))

    answer = generate_claims(llm, question, context, prompts, timings)
    if answer is None:
        log.warning("Model returned invalid claims JSON.")
        return REFUSAL_MESSAGE
    if not answer.claims:
        log.info("Model returned no claims.")
        return REFUSAL_MESSAGE
    if any(alias not in evidence for claim in answer.claims for alias in claim.citations):
        log.warning("Model cited an unknown evidence number.")
        return REFUSAL_MESSAGE

    if VERIFY_CLAIMS and not verify_claims(llm, question, answer, evidence, prompts, timings):
        log.info("Claim verification failed.")
        return REFUSAL_MESSAGE

    with timings.step("render_answer"):
        return render_answer(answer, evidence)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Citation-enforced RAG application")
    parser.add_argument("question", nargs="?", default="How do MCP and ChromaDB fit into a lean MVP?")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Print retrieved document chunks without calling the chat model.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Log pipeline timings.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="[%(levelname)s] %(message)s",
    )

    mode = "retrieval_only" if args.retrieval_only else "answer"
    timings = RunTimingRecorder(TIMINGS_CSV, args.question, mode)
    status = "started"
    exit_code = 0
    try:
        with timings.step("load_prompt_config"):
            prompts = load_prompt_config()
            timings.prompt_version = prompts.version

        with timings.step("load_api_key"):
            api_key = get_api_key()
        with timings.step("build_vectorstore"):
            vectorstore = build_vectorstore(api_key)
        with timings.step("build_reranker"):
            reranker = get_reranker()
        if args.retrieval_only:
            show_retrieval(args.question, vectorstore, reranker, timings)
        else:
            with timings.step("build_llm"):
                llm = build_llm(api_key)
            print(answer_question(args.question, vectorstore, llm, reranker, prompts, timings))
        status = "completed"
    except Exception as exc:
        status = f"error:{type(exc).__name__}"
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        exit_code = 1
    finally:
        timings.write(status)

    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
