FROM ghcr.io/astral-sh/uv:0.12.1 AS uv
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/cache/huggingface

WORKDIR /app
COPY --from=uv /uv /uvx /bin/

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY config ./config
COPY ingest.py main.py ./

RUN uv sync --frozen --no-dev && \
    mkdir -p /app/chroma_db /app/data/docs /app/logs /cache/huggingface && \
    useradd --create-home --uid 10001 appuser && \
    chown -R appuser:appuser /app /cache/huggingface

ENV PATH="/app/.venv/bin:$PATH"
USER appuser
EXPOSE 8000

CMD ["rag-web", "--host", "0.0.0.0", "--port", "8000"]
