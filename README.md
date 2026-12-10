# RAG MVP

## Setup

```bash
uv sync
```

Ensure the existing `.env` file contains `OPENROUTER_API_KEY`. Optionally change `CHAT_MODEL`, `EMBEDDING_MODEL`, or `CHROMA_COLLECTION` there.

Add PDFs, Markdown, or text files to `data/docs/`. For web pages, set `DOC_URLS` to comma-separated URLs.

Run the offline regression suite with:

```bash
uv run python -m unittest discover -s tests -v
```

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

## Run the FastAPI service

Start the API after ingesting documents:

```bash
uv run rag-web
```

Use `--host`, `--port`, or `--reload` to override the development defaults. The application initializes the prompt configuration, Chroma store, language model, and local reranker during startup while retaining the existing CLI workflow.

Check service state:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
```

Send a RAG question:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"How do MCP and ChromaDB fit into a lean MVP?"}'
```

The response contains the rendered citation-enforced answer, an `answered` or `refused` outcome, and a `run_id`. Each request records API-mode step timings to `logs/run_timings.csv`.

## Test the API outside the RAG pipeline

Run direct requests to the configured OpenRouter chat and embedding endpoints without Chroma, BM25, reranking, prompt formatting, or claim verification:

```bash
uv run python api_smoke_test.py
```

This reports pass/fail and elapsed time for each API independently. Isolate one endpoint or change the deadline when diagnosing a specific failure:

```bash
uv run python api_smoke_test.py --chat-only --timeout 15
uv run python api_smoke_test.py --embeddings-only --timeout 15
```

`API_SMOKE_TIMEOUT` can set the default per-request timeout. A passing embedding test plus a failing chat test indicates that connectivity/authentication works but the configured chat model or provider route is timing out.

## Prompt architecture

System and user prompts are versioned architecture artifacts in `config/prompts.toml`. The `version` value is recorded with every run so prompt changes can be correlated with answer and latency changes. Update the version whenever a prompt changes. `PROMPTS_CONFIG` can point to another TOML file; relative paths are resolved from the project root.

The loader validates both the prompt sections and their required placeholders before a query runs:

- `[claim_generation]`: `{question}` and `{context}`
- `[claim_verification]`: `{question}` and `{claims}`

## Run and step timings

Every query appends detailed timing rows to `logs/run_timings.csv`; the file is created automatically. Rows with the same `run_id` belong to one run, and `step=total_run` contains the complete elapsed time. Individual steps cover setup, dense and lexical retrieval, fusion, reranking, evidence preparation, claim generation, verification, and rendering. Failed steps include the exception in the `detail` column.

Use `-v` to print the timings to the terminal as well:

```bash
uv run python main.py "your question" -v
```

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
