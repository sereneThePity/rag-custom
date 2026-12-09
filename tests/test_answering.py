from __future__ import annotations

import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

from rag_custom.cli import (
    Claim,
    GroundedAnswer,
    format_citation_context,
    parse_json_model,
    verify_claims,
)
from rag_custom.observability import RunTimingRecorder
from rag_custom.prompt_config import load_prompt_config
from rag_custom.retrieval import RetrievedChunk


def evidence() -> dict[str, RetrievedChunk]:
    document = Document(page_content="Supported evidence", metadata={"source": "source.md"})
    return {"1": RetrievedChunk(document=document, fused_score=0.1, rerank_score=1.0)}


class AnsweringTests(unittest.TestCase):
    def test_claim_citation_aliases_are_normalized(self) -> None:
        claim = Claim.model_validate(
            {"text": "A claim", "citations": [1, "[2]", "CITE:3"]}
        )

        self.assertEqual(claim.citations, ["1", "2", "3"])

    def test_model_json_accepts_surrounding_text(self) -> None:
        response = SimpleNamespace(
            content='Here is the result: {"claims":[{"text":"A", "citations":["1"]}]}'
        )

        answer = parse_json_model(response, GroundedAnswer)

        self.assertIsNotNone(answer)
        assert answer is not None
        self.assertEqual(answer.claims[0].text, "A")

    def test_context_is_truncated_to_available_character_limit(self) -> None:
        with patch("rag_custom.cli.ANSWER_CONTEXT_CHAR_LIMIT", 30):
            context = format_citation_context(evidence())

        self.assertEqual(len(context), 30)
        self.assertNotIn("Supported evidence", context)

    def test_duplicate_verifier_output_is_rejected(self) -> None:
        answer = GroundedAnswer(
            claims=[Claim(text="A claim", citations=["1"])]
        )

        class FakeLlm:
            def invoke(self, _messages):
                del _messages
                return SimpleNamespace(
                    content=(
                        '{"verdicts":['
                        '{"claim_index":0,"verdict":"supported"},'
                        '{"claim_index":0,"verdict":"supported"}]}'
                    )
                )

        timings = RunTimingRecorder(Path(os.devnull), "question", "test")

        self.assertFalse(
            verify_claims(
                cast(ChatOpenAI, FakeLlm()),
                "question",
                answer,
                evidence(),
                load_prompt_config(),
                timings,
            )
        )


if __name__ == "__main__":
    unittest.main()
