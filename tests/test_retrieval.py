from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document

from rag_custom.retrieval import (
    BM25Index,
    chunk_id,
    hybrid_retrieve,
    reciprocal_rank_fusion,
    save_bm25_index,
    tokenize,
)


class RetrievalTests(unittest.TestCase):
    def test_tokenize_is_case_insensitive_and_word_based(self) -> None:
        self.assertEqual(tokenize("RBI's AI-policy, 2026"), ["rbi", "s", "ai", "policy", "2026"])

    def test_chunk_id_reuses_persisted_identifier(self) -> None:
        document = Document(page_content="text", metadata={"chunk_id": "known-id"})

        self.assertEqual(chunk_id(document, 99), "known-id")

    def test_reciprocal_rank_fusion_deduplicates_chunks(self) -> None:
        shared = Document(page_content="shared", metadata={"chunk_id": "shared"})
        vector_only = Document(page_content="vector", metadata={"chunk_id": "vector"})
        bm25_only = Document(page_content="bm25", metadata={"chunk_id": "bm25"})

        fused = reciprocal_rank_fusion([[shared, vector_only], [shared, bm25_only]])

        self.assertEqual(len(fused), 3)
        self.assertEqual(fused[0][0].metadata["chunk_id"], "shared")
        self.assertEqual(fused[0][2:], (1, 1))

    def test_bm25_index_round_trips_saved_chunks(self) -> None:
        chunks = [
            Document(page_content="responsible finance AI", metadata={"source": "a.md"}),
            Document(page_content="weather forecast", metadata={"source": "b.md"}),
        ]

        with tempfile.TemporaryDirectory() as directory:
            index_directory = Path(directory)
            save_bm25_index(chunks, index_directory)
            index = BM25Index.load(index_directory)

            self.assertIsNotNone(index)
            assert index is not None
            results = index.search("finance", 2)
            self.assertEqual(results[0].metadata["source"], "a.md")
            self.assertIn("chunk_id", results[0].metadata)

    def test_malformed_reranker_output_falls_back_to_fused_ranking(self) -> None:
        document = Document(page_content="shared", metadata={"chunk_id": "shared"})

        class FakeVectorStore:
            def similarity_search(self, query: str, k: int) -> list[Document]:
                del query, k
                return [document]

        class BrokenReranker:
            def rerank(self, query: str, documents: list[Document]) -> list[float]:
                del query, documents
                return []

        with tempfile.TemporaryDirectory() as directory:
            results = hybrid_retrieve(
                "shared", FakeVectorStore(), Path(directory), BrokenReranker()
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].document.metadata["chunk_id"], "shared")
        self.assertIsNone(results[0].rerank_score)


if __name__ == "__main__":
    unittest.main()
