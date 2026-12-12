from __future__ import annotations

import csv
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from rag_custom.api import RagRuntime, create_app
from rag_custom.cli import REFUSAL_MESSAGE
from rag_custom.ingestion import IngestionResult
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

    def test_document_upload_rebuilds_and_refreshes_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = replace(load_settings(), docs_dir=Path(directory))
            runtime = replace(ready_runtime(), settings=settings)
            result = IngestionResult(
                raw_documents=1,
                chunks=3,
                skipped_documents=0,
                collection="rag_docs",
            )
            with (
                patch("rag_custom.api.ingest_documents", return_value=result) as ingest,
                TestClient(create_app(lambda: runtime)) as client,
            ):
                response = client.post(
                    "/documents",
                    files=[("files", ("guide.txt", b"A useful guide.", "text/plain"))],
                )
                documents = client.get("/documents")

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["uploaded_files"], ["guide.txt"])
            self.assertEqual(response.json()["chunks"], 3)
            self.assertTrue(response.json()["ready"])
            ingest.assert_called_once_with(settings)
            self.assertTrue((Path(directory) / "guide.txt").is_file())
            self.assertEqual(documents.json()["documents"][0]["name"], "guide.txt")

    def test_document_upload_rejects_unsupported_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime = replace(
                ready_runtime(), settings=replace(load_settings(), docs_dir=Path(directory))
            )
            with (
                patch("rag_custom.api.ingest_documents") as ingest,
                TestClient(create_app(lambda: runtime)) as client,
            ):
                response = client.post(
                    "/documents",
                    files=[("files", ("image.png", b"png", "image/png"))],
                )

            self.assertEqual(response.status_code, 400)
            ingest.assert_not_called()
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_document_upload_enforces_file_size_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = replace(
                load_settings(),
                docs_dir=Path(directory),
                upload_max_file_bytes=8,
            )
            runtime = replace(ready_runtime(), settings=settings)
            with (
                patch("rag_custom.api.ingest_documents") as ingest,
                TestClient(create_app(lambda: runtime)) as client,
            ):
                response = client.post(
                    "/documents",
                    files=[("files", ("large.txt", b"too much data", "text/plain"))],
                )

            self.assertEqual(response.status_code, 413)
            ingest.assert_not_called()
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_document_upload_hides_ingestion_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = replace(load_settings(), docs_dir=Path(directory))
            runtime = replace(ready_runtime(), settings=settings)
            with (
                patch(
                    "rag_custom.api.ingest_documents",
                    side_effect=RuntimeError("secret provider error"),
                ),
                TestClient(create_app(lambda: runtime)) as client,
            ):
                response = client.post(
                    "/documents",
                    files=[("files", ("guide.txt", b"Guide", "text/plain"))],
                )

            self.assertEqual(response.status_code, 503)
            self.assertIn("ingestion could not be completed", response.text)
            self.assertNotIn("secret provider error", response.text)

    def test_document_replacement_preserves_name_and_rebuilds_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = replace(load_settings(), docs_dir=Path(directory))
            runtime = replace(ready_runtime(), settings=settings)
            path = Path(directory) / "guide.txt"
            path.write_text("Old content", encoding="utf-8")
            result = IngestionResult(1, 4, 0, "rag_docs")
            with (
                patch("rag_custom.api.ingest_documents", return_value=result) as ingest,
                TestClient(create_app(lambda: runtime)) as client,
            ):
                response = client.put(
                    "/documents/guide.txt",
                    files={"file": ("updated.txt", b"New content", "text/plain")},
                )

            self.assertEqual(response.status_code, 200)
            self.assertEqual(path.read_text(encoding="utf-8"), "New content")
            self.assertEqual(response.json()["uploaded_files"], ["guide.txt"])
            ingest.assert_called_once_with(settings)

    def test_document_delete_rebuilds_and_removes_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = replace(load_settings(), docs_dir=Path(directory))
            runtime = replace(ready_runtime(), settings=settings)
            path = Path(directory) / "guide.txt"
            path.write_text("Guide", encoding="utf-8")
            (Path(directory) / "other.txt").write_text("Other", encoding="utf-8")
            result = IngestionResult(1, 2, 0, "rag_docs")
            with (
                patch("rag_custom.api.ingest_documents", return_value=result) as ingest,
                TestClient(create_app(lambda: runtime)) as client,
            ):
                response = client.delete("/documents/guide.txt")

            self.assertEqual(response.status_code, 200)
            self.assertFalse(path.exists())
            self.assertTrue(response.json()["ready"])
            ingest.assert_called_once_with(settings)

    def test_deleting_last_document_marks_runtime_unready(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = replace(load_settings(), docs_dir=Path(directory))
            runtime = replace(ready_runtime(), settings=settings)
            (Path(directory) / "guide.txt").write_text("Guide", encoding="utf-8")
            result = IngestionResult(0, 0, 0, "rag_docs")
            with (
                patch("rag_custom.api.ingest_documents", return_value=result),
                TestClient(create_app(lambda: runtime)) as client,
            ):
                response = client.delete("/documents/guide.txt")
                readiness = client.get("/ready")

            self.assertEqual(response.status_code, 200)
            self.assertFalse(response.json()["ready"])
            self.assertEqual(readiness.status_code, 503)

    def test_document_operations_reject_paths_outside_docs_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = replace(load_settings(), docs_dir=Path(directory))
            runtime = replace(ready_runtime(), settings=settings)
            with TestClient(create_app(lambda: runtime)) as client:
                response = client.delete("/documents/..%2Fsecret.txt")

            self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
