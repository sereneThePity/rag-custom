import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.messages import HumanMessage
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.agents import create_agent
from pydantic import SecretStr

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


@tool
def search_knowledge_base(query: str) -> str:
    """Search indexed documents and return chunks with source metadata for citations."""
    results = vectorstore.similarity_search(query, k=4)
    formatted = []

    for index, document in enumerate(results, start=1):
        source = document.metadata.get("source", "unknown")
        page = document.metadata.get("page")
        location = f"{source} (page {page + 1})" if page is not None else source
        formatted.append(f"[Source {index}: {location}]\n{document.page_content}")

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
    results = vectorstore.similarity_search(query, k=4)
    if not results:
        print("No retrieved chunks.")
        return

    for index, document in enumerate(results, start=1):
        source = document.metadata.get("source", "unknown")
        page = document.metadata.get("page")
        location = f"{source} (page {page + 1})" if page is not None else source
        print(f"\n--- Retrieved chunk {index}: {location} ---")
        print(document.page_content)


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

    result = agent.invoke(
        {"messages": [HumanMessage(content=args.question)]}
    )
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()