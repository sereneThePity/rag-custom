import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Literal, TypeVar

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel, Field, SecretStr, field_validator

from rag_custom.retrieval import (
    RetrievedChunk,
    format_location,
    get_reranker,
    hybrid_retrieve,
)

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "rag_docs")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "openai/gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small")
MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "0.0"))
MIN_EVIDENCE_CHUNKS = int(os.getenv("MIN_EVIDENCE_CHUNKS", "1"))
ANSWER_TOP_K = int(os.getenv("ANSWER_TOP_K", "2"))
ANSWER_CONTEXT_CHAR_LIMIT = int(os.getenv("ANSWER_CONTEXT_CHAR_LIMIT", "6000"))
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))
VERIFY_CLAIMS = os.getenv("VERIFY_CLAIMS", "true").strip().lower() not in {
    "0", "false", "no", "off",
}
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
        # Models often emit 1, "[1]" or "CITE:1" instead of "1".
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
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY in your environment or .env file.")
    return api_key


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
    """Map short citation aliases ("1", "2", ...) to the chunks sent to the model."""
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


def timed_invoke(llm: ChatOpenAI, label: str, messages):
    started = time.perf_counter()
    response = llm.invoke(messages)
    log.info("%s finished in %.1fs", label, time.perf_counter() - started)
    return response


def generate_claims(llm: ChatOpenAI, question: str, context: str) -> GroundedAnswer | None:
    response = timed_invoke(llm, "claim generation", [
        SystemMessage(content=(
            "Answer only from the retrieved evidence. Each claim must cite one or more "
            'evidence numbers shown in square brackets, e.g. "1". '
            "Do not add uncited claims, common knowledge, or speculation. "
            'If the evidence is insufficient, return {"claims":[]}. '
            'Return only JSON: {"claims":[{"text":"...","citations":["1"]}]}'
        )),
        HumanMessage(content=f"Question: {question}\n\nRetrieved evidence:\n{context}"),
    ])
    return parse_json_model(response, GroundedAnswer)


def verify_claims(
    llm: ChatOpenAI,
    question: str,
    answer: GroundedAnswer,
    evidence: dict[str, RetrievedChunk],
) -> bool:
    sections = []
    for index, claim in enumerate(answer.claims):
        cited = "\n\n".join(
            f"[{alias}] {evidence[alias].document.page_content}"
            for alias in dict.fromkeys(claim.citations)
        )
        sections.append(f"Claim {index}: {claim.text}\nCited evidence:\n{cited}")

    response = timed_invoke(llm, "claim verification", [
        SystemMessage(content=(
            "You verify whether each claim is supported by only its cited evidence. "
            "Do not use outside knowledge. Return only JSON: "
            '{"verdicts":[{"claim_index":0,"verdict":"supported"}]}. '
            "Verdict must be supported, unsupported, or insufficient."
        )),
        HumanMessage(content=f"Question: {question}\n\nClaims to verify:\n\n" + "\n\n".join(sections)),
    ])
    verification = parse_json_model(response, EvidenceVerification)
    if verification is None:
        log.warning("Verifier returned unparseable output.")
        return False

    verdicts = {item.claim_index: item.verdict for item in verification.verdicts}
    log.info("Verdicts: %s", verdicts)
    return set(verdicts) == set(range(len(answer.claims))) and all(
        verdict == "supported" for verdict in verdicts.values()
    )


def render_answer(answer: GroundedAnswer, evidence: dict[str, RetrievedChunk]) -> str:
    lines = [
        f"- {claim.text} " + " ".join(f"[{alias}]" for alias in dict.fromkeys(claim.citations))
        for claim in answer.claims
    ]
    cited = dict.fromkeys(alias for claim in answer.claims for alias in claim.citations)
    sources = [f"- [{alias}] {format_location(evidence[alias].document)}" for alias in cited]
    return "\n".join(lines) + "\n\nSources:\n" + "\n".join(sources)


def show_retrieval(question: str, vectorstore: Chroma, reranker) -> None:
    results = hybrid_retrieve(question, vectorstore, CHROMA_DIR, reranker)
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


def answer_question(question: str, vectorstore: Chroma, llm: ChatOpenAI, reranker) -> str:
    started = time.perf_counter()
    results = hybrid_retrieve(question, vectorstore, CHROMA_DIR, reranker)
    log.info(
        "Retrieved %d chunk(s) in %.1fs (reranker=%s)",
        len(results), time.perf_counter() - started, "on" if reranker else "off",
    )

    if not evidence_gate(results, reranker):
        log.info("Evidence gate failed.")
        return REFUSAL_MESSAGE

    evidence = build_evidence(results)
    context = format_citation_context(evidence)
    log.info("Answer context: %d chunk(s), %d characters", len(evidence), len(context))

    answer = generate_claims(llm, question, context)
    if answer is None:
        log.warning("Model returned invalid claims JSON.")
        return REFUSAL_MESSAGE
    if not answer.claims:
        log.info("Model returned no claims.")
        return REFUSAL_MESSAGE
    if any(alias not in evidence for claim in answer.claims for alias in claim.citations):
        log.warning("Model cited an unknown evidence number.")
        return REFUSAL_MESSAGE

    if VERIFY_CLAIMS and not verify_claims(llm, question, answer, evidence):
        log.info("Claim verification failed.")
        return REFUSAL_MESSAGE

    return render_answer(answer, evidence)


def main() -> None:
    parser = argparse.ArgumentParser(description="Citation-enforced RAG application")
    parser.add_argument("question", nargs="?", default="How do MCP and ChromaDB fit into a lean MVP?")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Print retrieved document chunks without calling the chat model.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Log pipeline timings.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="[%(levelname)s] %(message)s",
    )

    try:
        api_key = get_api_key()
        vectorstore = build_vectorstore(api_key)
        reranker = get_reranker()
        if args.retrieval_only:
            show_retrieval(args.question, vectorstore, reranker)
            return
        print(answer_question(args.question, vectorstore, build_llm(api_key), reranker))
    except Exception as exc:
        # Infrastructure failures (timeout, auth, network) must not look like "no evidence".
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
