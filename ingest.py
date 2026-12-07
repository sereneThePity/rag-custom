import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
)
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import SecretStr

from rag_custom.retrieval import chunk_id, save_bm25_index

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
DOCS_DIR = PROJECT_ROOT / "data" / "docs"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "rag_docs")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small")


def load_raw_docs() -> list[Document]:
    docs: list[Document] = []
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    for path in DOCS_DIR.rglob("*"):
        if not path.is_file():
            continue

        try:
            if path.suffix.lower() == ".pdf":
                loaded = PyPDFLoader(str(path)).load()
            elif path.suffix.lower() in {".md", ".markdown", ".txt"}:
                loaded = TextLoader(str(path), encoding="utf-8").load()
            else:
                continue
        except Exception as exc:
            print(f"Skipping {path}: {exc}")
            continue

        source = path.relative_to(PROJECT_ROOT).as_posix()
        for document in loaded:
            document.metadata["source"] = source
            document.metadata["file_type"] = path.suffix.lower().lstrip(".")
        docs.extend(loaded)

    urls = [
        url.strip()
        for url in os.getenv("DOC_URLS", "").split(",")
        if url.strip()
    ]
    for url in urls:
        try:
            loaded = WebBaseLoader(url).load()
        except Exception as exc:
            print(f"Skipping URL {url}: {exc}")
            continue

        for document in loaded:
            document.metadata["source"] = url
            document.metadata["file_type"] = "url"
        docs.extend(loaded)

    return docs


def get_embeddings() -> OpenAIEmbeddings:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY in your environment or .env file.")

    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=SecretStr(api_key),
        base_url=OPENROUTER_BASE_URL,
    )


def main() -> None:
    raw_docs = load_raw_docs()
    if not raw_docs:
        print(f"No documents found in {DOCS_DIR} or DOC_URLS.")
        return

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

    embeddings = get_embeddings()

    existing_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    try:
        existing_store.delete_collection()
    except Exception:
        pass

    Chroma.from_documents(
        documents=chunks,
        ids=ids,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
    )
    save_bm25_index(chunks, CHROMA_DIR)

    print(
        f"Ingested {len(chunks)} chunks from {len(raw_docs)} raw documents/pages "
        f"into {COLLECTION_NAME} and rebuilt the BM25 corpus."
    )


if __name__ == "__main__":
    main()