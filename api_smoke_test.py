from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv

load_dotenv()

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_CHAT_MODEL = "openai/gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "openai/text-embedding-3-small"


@dataclass(frozen=True)
class ApiResult:
    name: str
    passed: bool
    duration_ms: float
    detail: str


def post_json(url: str, api_key: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = Request(
        url=url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-Title": "rag-custom API smoke test",
        },
    )
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def test_chat(api_key: str, base_url: str, model: str, timeout: float) -> ApiResult:
    started = time.perf_counter()
    try:
        response = post_json(
            f"{base_url}/chat/completions",
            api_key,
            {
                "model": model,
                "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
                "temperature": 0,
                "max_tokens": 4,
            },
            timeout,
        )
        content = response["choices"][0]["message"].get("content", "")
        detail = f"model={model}, reply={str(content).strip()!r}"
        return ApiResult("chat", True, (time.perf_counter() - started) * 1000, detail)
    except Exception as exc:
        return failure_result("chat", started, exc)


def test_embeddings(api_key: str, base_url: str, model: str, timeout: float) -> ApiResult:
    started = time.perf_counter()
    try:
        response = post_json(
            f"{base_url}/embeddings",
            api_key,
            {"model": model, "input": "API health check"},
            timeout,
        )
        vector = response["data"][0]["embedding"]
        detail = f"model={model}, dimensions={len(vector)}"
        return ApiResult("embeddings", True, (time.perf_counter() - started) * 1000, detail)
    except Exception as exc:
        return failure_result("embeddings", started, exc)


def failure_result(name: str, started: float, exc: Exception) -> ApiResult:
    if isinstance(exc, HTTPError):
        try:
            body = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            body = ""
        detail = f"HTTP {exc.code}: {body or exc.reason}"
    elif isinstance(exc, URLError):
        detail = f"{type(exc.reason).__name__}: {exc.reason}"
    elif isinstance(exc, TimeoutError):
        detail = "Request timed out."
    else:
        detail = f"{type(exc).__name__}: {exc}"
    return ApiResult(name, False, (time.perf_counter() - started) * 1000, detail)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test OpenRouter chat and embedding endpoints outside the RAG pipeline."
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--chat-only", action="store_true", help="Test only chat completion.")
    selection.add_argument(
        "--embeddings-only", action="store_true", help="Test only embeddings."
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=float(os.getenv("API_SMOKE_TIMEOUT", "30")),
        help="Per-request timeout in seconds (default: 30).",
    )
    args = parser.parse_args()

    if args.timeout <= 0:
        parser.error("--timeout must be greater than zero")

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: OPENROUTER_API_KEY is not configured.", file=sys.stderr)
        raise SystemExit(1)

    base_url = os.getenv("OPENROUTER_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    chat_model = os.getenv("CHAT_MODEL", DEFAULT_CHAT_MODEL)
    embedding_model = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

    results: list[ApiResult] = []
    if not args.chat_only:
        results.append(test_embeddings(api_key, base_url, embedding_model, args.timeout))
    if not args.embeddings_only:
        results.append(test_chat(api_key, base_url, chat_model, args.timeout))

    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(f"[{status}] {result.name} ({result.duration_ms:.1f}ms): {result.detail}")

    if not all(result.passed for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
