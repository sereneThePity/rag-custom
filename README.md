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

## Ask the RAG application

```bash
uv run python main.py "your question"
```

Retrieval runs BM25 and Chroma vector search, deduplicates and fuses candidates with reciprocal-rank fusion, reranks them with a local Sentence Transformers cross-encoder, and sends only the final top chunks to the answer pipeline.

Responses are citation-enforced: the system refuses if reranking is unavailable, evidence is below the configured threshold, citations are malformed or unknown, or the cited evidence does not support the generated claims.

## Retrieval and citation configuration

- `VECTOR_CANDIDATES`: dense candidates to retrieve, default `30`
- `BM25_CANDIDATES`: lexical candidates to retrieve, default `30`
- `HYBRID_VECTOR_WEIGHT`: dense result weight, default `1.0`
- `HYBRID_BM25_WEIGHT`: lexical result weight, default `1.0`
- `RERANK_CANDIDATES`: fused candidates sent to the reranker, default `40`
- `RERANK_TOP_K`: final chunks passed to the agent, default `4`
- `RERANK_ENABLED`: set to `false` to skip reranking, default `true`
- `RERANK_MODEL`: local Sentence Transformers cross-encoder model name, default `cross-encoder/ms-marco-MiniLM-L-6-v2`
- `MIN_RERANK_SCORE`: minimum reranker score required for retrieved evidence, default `0.0`
- `MIN_EVIDENCE_CHUNKS`: minimum number of chunks meeting the reranker threshold, default `1`
- `ANSWER_TOP_K`: number of highest-ranked retrieved chunks included in model context, default `2`
- `ANSWER_CONTEXT_CHAR_LIMIT`: maximum citation context characters sent to the model, default `6000`
