from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rag_custom.prompt_config import load_prompt_config


class PromptConfigTests(unittest.TestCase):
    def test_default_config_renders_required_values(self) -> None:
        config = load_prompt_config()

        generation = config.claim_generation.render_human(
            {"question": "What?", "context": "Evidence"}
        )
        verification = config.claim_verification.render_human(
            {"question": "What?", "claims": "A claim"}
        )

        self.assertIn("What?", generation)
        self.assertIn("Evidence", generation)
        self.assertIn("A claim", verification)

    def test_missing_required_placeholder_is_rejected(self) -> None:
        content = """\
version = "1"

[claim_generation]
system = "system"
human = "{question}"

[claim_verification]
system = "system"
human = "{question} {claims}"
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.toml"
            path.write_text(content, encoding="utf-8")

            with self.assertRaisesRegex(ValueError, r"\{context\}"):
                load_prompt_config(path)


if __name__ == "__main__":
    unittest.main()
