from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from rag_custom.settings import PROJECT_ROOT

DEFAULT_PROMPTS_PATH = PROJECT_ROOT / "config" / "prompts.toml"


@dataclass(frozen=True)
class PromptTemplate:
    system: str
    human: str

    def render_human(self, values: Mapping[str, str]) -> str:
        try:
            return self.human.format(**values)
        except KeyError as exc:
            raise ValueError(f"Missing prompt value: {exc.args[0]}") from exc


@dataclass(frozen=True)
class PromptConfig:
    version: str
    claim_generation: PromptTemplate
    claim_verification: PromptTemplate


def _prompt_path() -> Path:
    configured_path = os.getenv("PROMPTS_CONFIG")
    if not configured_path:
        return DEFAULT_PROMPTS_PATH

    path = Path(configured_path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _load_template(section: object, name: str) -> PromptTemplate:
    if not isinstance(section, dict):
        raise ValueError(f"Missing [{name}] prompt section.")

    system = section.get("system")
    human = section.get("human")
    if not isinstance(system, str) or not system.strip():
        raise ValueError(f"[{name}] prompt must define a non-empty system value.")
    if not isinstance(human, str) or not human.strip():
        raise ValueError(f"[{name}] prompt must define a non-empty human value.")
    return PromptTemplate(system=system, human=human)


def _require_placeholders(template: PromptTemplate, name: str, required: set[str]) -> None:
    missing = sorted(placeholder for placeholder in required if f"{{{placeholder}}}" not in template.human)
    if missing:
        placeholders = ", ".join(f"{{{item}}}" for item in missing)
        raise ValueError(f"[{name}] human prompt is missing required placeholders: {placeholders}")


def load_prompt_config(path: Path | None = None) -> PromptConfig:
    prompts_path = path or _prompt_path()
    if not prompts_path.is_file():
        raise FileNotFoundError(f"Prompt configuration not found: {prompts_path}")

    with prompts_path.open("rb") as handle:
        data = tomllib.load(handle)

    version = data.get("version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Prompt configuration must define a non-empty version.")

    claim_generation = _load_template(data.get("claim_generation"), "claim_generation")
    claim_verification = _load_template(data.get("claim_verification"), "claim_verification")
    _require_placeholders(claim_generation, "claim_generation", {"question", "context"})
    _require_placeholders(claim_verification, "claim_verification", {"question", "claims"})

    return PromptConfig(
        version=version,
        claim_generation=claim_generation,
        claim_verification=claim_verification,
    )
