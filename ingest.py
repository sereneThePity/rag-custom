from __future__ import annotations

from rag_custom.ingestion import ingest_documents
from rag_custom.settings import load_settings


def main() -> None:
    settings = load_settings()
    result = ingest_documents(settings)
    if not result.raw_documents:
        print(f"No documents found in {settings.docs_dir} or DOC_URLS.")
        return
    print(
        f"Ingested {result.chunks} chunks from {result.raw_documents} raw documents/pages "
        f"into {result.collection} and rebuilt the BM25 corpus."
    )
    if result.skipped_documents:
        print(f"Skipped {result.skipped_documents} unreadable document(s)/URL(s).")


if __name__ == "__main__":
    main()