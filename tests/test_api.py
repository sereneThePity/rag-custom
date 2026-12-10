from __future__ import annotations

import csv
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from rag_custom.api import RagRuntime, create_app
from rag_custom.cli import REFUSAL_MESSAGE
from rag_custom.prompt_config import load_prompt_config
from rag_custom.settings import load_settings


def ready_runtime() -> RagRuntime:
    return RagRuntime(
        settings=load_settings(),
        prompts=load_prompt_config(),
        vectorstore=object(),
        llm=object(),
        reranker=object(),
        ready=True,
    )


class ApiTests(unittest.TestCase):
    def test_health_and_readiness_routes(self) -> None:
        with TestClient(create_app(lambda: ready_runtime())) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.get("/ready").json(), {"ready": True, "reason": None})

    def test_readiness_returns_503_when_initialization_failed(self) -> None:
        runtime = RagRuntime(
            settings=load_settings(),
            prompts=None,
            vectorstore=None,
            llm=None,
            reranker=None,
            ready=False,
            unavailable_reason="RuntimeError: missing index",
        )
        with TestClient(create_app(lambda: runtime)) as client:
            response = client.get("/ready")

        self.assertEqual(response.status_code, 503)
        self.assertFalse(response.json()["detail"]["ready"])

    def test_query_rejects_a_blank_question(self) -> None:
        with TestClient(create_app(lambda: ready_runtime())) as client:
            response = client.post("/query", json={"question": "   "})

        self.assertEqual(response.status_code, 422)

    def test_query_returns_answer_and_records_timing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            timings_path = Path(directory) / "timings.csv"
            with (
                patch("rag_custom.api.TIMINGS_CSV", timings_path),
                patch("rag_custom.api.answer_question", return_value="A cited answer [1]"),
                TestClient(create_app(lambda: ready_runtime())) as client,
            ):
                response = client.post("/query", json={"question": "  A question?  "})

            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["outcome"], "answered")
            self.assertTrue(body["run_id"])
            self.assertEqual(body["answer"], "A cited answer [1]")

            with timings_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(rows)
            self.assertTrue(all(row["mode"] == "api" for row in rows))
            self.assertEqual(len({row["run_id"] for row in rows}), 1)

    def test_query_maps_existing_refusal_to_refused_outcome(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch("rag_custom.api.TIMINGS_CSV", Path(directory) / "timings.csv"),
                patch("rag_custom.api.answer_question", return_value=REFUSAL_MESSAGE),
                TestClient(create_app(lambda: ready_runtime())) as client,
            ):
                response = client.post("/query", json={"question": "Unknown question"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["outcome"], "refused")
        self.assertEqual(response.json()["answer"], REFUSAL_MESSAGE)

    def test_concurrent_queries_receive_distinct_run_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch("rag_custom.api.TIMINGS_CSV", Path(directory) / "timings.csv"),
                patch("rag_custom.api.answer_question", return_value="Concurrent answer"),
                TestClient(create_app(lambda: ready_runtime())) as client,
            ):
                questions = [{"question": f"Question {index}"} for index in range(5)]
                with ThreadPoolExecutor(max_workers=5) as executor:
                    responses = list(
                        executor.map(lambda body: client.post("/query", json=body), questions)
                    )

        self.assertTrue(all(response.status_code == 200 for response in responses))
        run_ids = {response.json()["run_id"] for response in responses}
        self.assertEqual(len(run_ids), len(responses))

    def test_query_returns_503_without_leaking_upstream_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch("rag_custom.api.TIMINGS_CSV", Path(directory) / "timings.csv"),
                patch(
                    "rag_custom.api.answer_question",
                    side_effect=RuntimeError("secret provider detail"),
                ),
                TestClient(create_app(lambda: ready_runtime())) as client,
            ):
                response = client.post("/query", json={"question": "A question"})

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], "RAG query could not be completed.")
        self.assertNotIn("secret provider detail", response.text)

    def test_unready_runtime_does_not_call_rag_pipeline(self) -> None:
        runtime = RagRuntime(
            settings=load_settings(),
            prompts=None,
            vectorstore=None,
            llm=None,
            reranker=None,
            ready=False,
        )
        with (
            patch("rag_custom.api.answer_question") as answer,
            TestClient(create_app(lambda: runtime)) as client,
        ):
            response = client.post("/query", json={"question": "A question"})

        self.assertEqual(response.status_code, 503)
        answer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
