# RAG Custom

A citation-enforced RAG service with a React chat frontend, document upload and indexing, hybrid Chroma/BM25 retrieval, local cross-encoder reranking, and Docker Compose packaging.

## Local Python setup

```bash
uv sync
cp .env.example .env
```

Set `OPENROUTER_API_KEY` in `.env`. The optional model, retrieval, upload, and prompt values are documented in `.env.example`.

Run the offline regression suite:

```bash
uv run python -m unittest discover -s tests -v
```

## Add documents

You can place PDF, Markdown, or text files in `data/docs/`, or set `DOC_URLS` to comma-separated web pages. Then run:

```bash
uv run python ingest.py
```

This performs a full rebuild of the Chroma collection and persisted BM25 corpus, removing stale chunks and duplicates. Since rebuilding replaces the active indexes, do not ingest while API queries are running outside the API upload workflow.

The web API also accepts document uploads with `POST /documents` using multipart fields named `files`. Uploads validate filename, extension, count, and size, then synchronously rebuild both indexes and refresh the running RAG runtime. `GET /documents` returns stored filenames and sizes.

Default upload limits are 10 files and 25 MiB per file. Override them with `UPLOAD_MAX_FILES` and `UPLOAD_MAX_FILE_BYTES`.

## Run the API

```bash
uv run rag-web
```

Use `--host`, `--port`, or `--reload` for development. Check state at `/health` and `/ready`, then submit questions to `POST /query`:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"How do MCP and ChromaDB fit into a lean MVP?"}'
```

The response contains the rendered citation-enforced answer, an `answered` or `refused` outcome, and a `run_id`. Query and upload operations are serialized in the single-worker API process to avoid reading indexes during a rebuild.

## Run the React frontend

The frontend is in `frontend/` and uses React with Vite.

```bash
cd frontend
npm install
npm run dev
```

The Vite development server proxies `/api/*` to `http://localhost:8000/*`, so run the Python API separately. The UI provides chat history, readiness state, document listing, multi-file uploads, and ingestion progress/error reporting.

To build the static frontend:

```bash
npm run build
```

## Docker Compose

Copy and configure the environment template:

```bash
cp .env.example .env
```

Build and start the complete local stack:

```bash
docker compose up --build
```

Open <http://localhost:8080>. Nginx serves the React build and proxies `/api/*` to the private FastAPI service, avoiding cross-origin browser configuration. Port `8000` is not published directly.

The initial readiness response can be `503` when no index exists. Upload a PDF, Markdown, or text document from the frontend; the API will build the first index and become ready.

Compose persists these named volumes:

- `rag-docs`: uploaded source documents
- `rag-index`: Chroma and BM25 data
- `rag-logs`: request timing CSV
- `rag-model-cache`: downloaded Hugging Face reranker model

Useful commands:

```bash
docker compose logs -f api
docker compose down
docker compose down -v   # destructive: removes documents, indexes, logs, and model cache
```

Secrets are supplied at runtime through `.env` and are not copied into either image. The API runs as a non-root user. This local Compose setup does not include authentication, TLS, request rate limits, or multi-instance/distributed ingestion locking.

## Prompt and retrieval configuration

System and user prompts are versioned in `config/prompts.toml`. `PROMPTS_CONFIG` can point to another TOML file. Relative paths resolve from the project root. The loader validates required prompt placeholders before a query runs.

Key retrieval settings:

- `VECTOR_CANDIDATES`: dense candidate count, default `30`
- `BM25_CANDIDATES`: lexical candidate count, default `30`
- `HYBRID_VECTOR_WEIGHT`: dense fusion weight, default `1.0`
- `HYBRID_BM25_WEIGHT`: lexical fusion weight, default `1.0`
- `RERANK_CANDIDATES`: fused candidates sent to the reranker, default `40`
- `RERANK_TOP_K`: final retrieved chunks, default `4`
- `RERANK_ENABLED`: use the local reranker, default `true`
- `RERANK_MODEL`: Sentence Transformers cross-encoder model
- `MIN_RERANK_SCORE`: minimum evidence score, default `0.0`
- `MIN_EVIDENCE_CHUNKS`: minimum qualifying chunks, default `1`
- `ANSWER_TOP_K`: chunks included in model context, default `2`
- `ANSWER_CONTEXT_CHAR_LIMIT`: maximum citation context, default `6000`

## Diagnostics

Every question appends timing rows to `logs/run_timings.csv`. Rows with one `run_id` make up a single API or CLI run.

Direct provider smoke tests can be run with:

```bash
uv run python api_smoke_test.py
uv run python api_smoke_test.py --chat-only --timeout 15
uv run python api_smoke_test.py --embeddings-only --timeout 15
```

For retrieval-only inspection:

```bash
uv run python main.py "your question" --retrieval-only
```
