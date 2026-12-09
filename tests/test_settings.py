from __future__ import annotations

import unittest
from unittest.mock import patch

from rag_custom.settings import load_settings


class SettingsTests(unittest.TestCase):
    def test_boolean_values_are_parsed_consistently(self) -> None:
        with patch.dict(
            "os.environ", {"VERIFY_CLAIMS": "off", "RERANK_ENABLED": "yes"}
        ):
            settings = load_settings()

        self.assertFalse(settings.verify_claims)
        self.assertTrue(settings.rerank_enabled)

    def test_invalid_positive_limit_is_rejected(self) -> None:
        with patch.dict("os.environ", {"RERANK_TOP_K": "0"}):
            with self.assertRaisesRegex(ValueError, "RERANK_TOP_K"):
                load_settings()

    def test_non_finite_numeric_value_is_rejected(self) -> None:
        with patch.dict("os.environ", {"LLM_TIMEOUT": "nan"}):
            with self.assertRaisesRegex(ValueError, "LLM_TIMEOUT"):
                load_settings()


if __name__ == "__main__":
    unittest.main()
