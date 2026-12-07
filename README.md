# RAG MVP

## Setup

```bash
cp .env.example .env
uv sync
```

Set `OPENROUTER_API_KEY` in `.env`. Optionally change `CHAT_MODEL`, `EMBEDDING_MODEL`, or `CHROMA_COLLECTION`.

Add PDFs, Markdown, or text files to `data/docs/`. For web pages, set `DOC_URLS` to comma-separated URLs.

## Ingest documents

```bash
uv run python ingest.py
```

This rebuilds both the local Chroma vector collection and the persisted BM25 corpus, so stale chunks and duplicates are removed.

## Check hybrid retrieval

```bash
uv run python main.py "your question" --retrieval-only
```

The diagnostic view shows vector and BM25 ranks, reciprocal-rank-fusion score, reranker score, source, and final chunk content.

## Ask the RAG agent

```bash
uv run python main.py "your question"
```

Retrieval runs BM25 and Chroma vector search, deduplicates and fuses candidates with reciprocal-rank fusion, reranks them with a local Sentence Transformers cross-encoder, and sends only the final top chunks to the agent.

## Retrieval configuration

- `VECTOR_CANDIDATES`: dense candidates to retrieve, default `30`
- `BM25_CANDIDATES`: lexical candidates to retrieve, default `30`
- `HYBRID_VECTOR_WEIGHT`: dense result weight, default `1.0`
- `HYBRID_BM25_WEIGHT`: lexical result weight, default `1.0`
- `RERANK_CANDIDATES`: fused candidates sent to the reranker, default `40`
- `RERANK_TOP_K`: final chunks passed to the agent, default `4`
- `RERANK_ENABLED`: set to `false` to skip reranking, default `true`
- `RERANK_MODEL`: local Sentence Transformers cross-encoder model name, default `cross-encoder/ms-marco-MiniLM-L-6-v2`
