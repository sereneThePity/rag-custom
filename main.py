import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.messages import HumanMessage
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.agents import create_agent
from langgraph.errors import GraphRecursionError
from pydantic import SecretStr

from rag_custom.retrieval import (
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


def get_api_key() -> str:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY in your environment or .env file.")
    return api_key


api_key = get_api_key()
embeddings = OpenAIEmbeddings(
    model=EMBEDDING_MODEL,
    api_key=SecretStr(api_key),
    base_url=OPENROUTER_BASE_URL,
)
vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=str(CHROMA_DIR),
)
reranker = get_reranker()


@tool
def search_knowledge_base(query: str) -> str:
    """Search indexed documents and return reranked chunks with source metadata for citations."""
    results = hybrid_retrieve(query, vectorstore, CHROMA_DIR, reranker)
    formatted = []

    for index, result in enumerate(results, start=1):
        location = format_location(result.document)
        formatted.append(f"[Source {index}: {location}]\n{result.document.page_content}")

    if not formatted:
        return "No relevant documents were found."
    return "\n\n---\n\n".join(formatted)


llm = ChatOpenAI(
    model=CHAT_MODEL,
    api_key=SecretStr(api_key),
    base_url=OPENROUTER_BASE_URL,
    temperature=0,
)
agent = create_agent(
    llm,
    tools=[search_knowledge_base],
    system_prompt=(
        "Use the search_knowledge_base tool for questions about indexed documents. "
        "Base answers on retrieved content and cite the provided sources."
    ),
)


def show_retrieval(query: str) -> None:
    results = hybrid_retrieve(query, vectorstore, CHROMA_DIR, reranker)
    if not results:
        print("No retrieved chunks.")
        return

    for index, result in enumerate(results, start=1):
        location = format_location(result.document)
        rerank = (
            f", rerank={result.rerank_score:.4f}"
            if result.rerank_score is not None
            else ""
        )
        print(
            f"\n--- Retrieved chunk {index}: {location} "
            f"(fused={result.fused_score:.4f}, vector={result.vector_rank}, "
            f"bm25={result.bm25_rank}{rerank}) ---"
        )
        print(result.document.page_content)


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph RAG application")
    parser.add_argument("question", nargs="?", default="How do MCP and ChromaDB fit into a lean MVP?")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Print retrieved document chunks without calling the chat model.",
    )
    args = parser.parse_args()

    if args.retrieval_only:
        show_retrieval(args.question)
        return

    final_answer = None
    try:
        for update in agent.stream(
            {"messages": [HumanMessage(content=args.question)]},
            {"recursion_limit": 7},
            stream_mode="updates",
        ):
            for node, state in update.items():
                messages = state.get("messages", []) if isinstance(state, dict) else []
                if not messages:
                    continue

                message = messages[-1]
                content = getattr(message, "content", "")
                if content:
                    print(f"\n[{node}] {content}")
                    final_answer = content

    except GraphRecursionError:
        print("\nAgent stopped: the recursion limit was reached before a final answer.")
        print("Showing retrieved document chunks instead:")
        show_retrieval(args.question)
        return

    if final_answer:
        return

    print("No response was produced.")


if __name__ == "__main__":
    main()