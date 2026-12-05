# RAG MVP

## Setup

```bash
cp .env.example .env
```

Set `OPENROUTER_API_KEY` in `.env`. Optionally change `CHAT_MODEL`, `EMBEDDING_MODEL`, or `CHROMA_COLLECTION`.

Add PDFs, Markdown, or text files to `data/docs/`. For web pages, set `DOC_URLS` to comma-separated URLs.

## Ingest documents

```bash
uv run python ingest.py
```

This rebuilds the local Chroma collection so stale chunks and duplicates are removed.

## Check retrieval

```bash
uv run python main.py "your question" --retrieval-only
```

Confirm that the displayed chunks contain evidence for the answer.

## Ask the RAG agent

```bash
uv run python main.py "your question"
```
