from __future__ import annotations

import csv
import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Generator

log = logging.getLogger("rag")
_TIMINGS_WRITE_LOCK = Lock()
CSV_FIELDS = (
    "run_id",
    "started_at_utc",
    "ended_at_utc",
    "question",
    "mode",
    "status",
    "prompt_version",
    "step_order",
    "step",
    "duration_ms",
    "detail",
)


@dataclass
class StepTiming:
    step: str
    duration_ms: float
    detail: str = ""


class RunTimingRecorder:
    """Collect per-step timings and append one CSV row for each step and run total."""

    def __init__(
        self,
        csv_path: Path,
        question: str,
        mode: str,
        prompt_version: str = "unavailable",
    ) -> None:
        self.csv_path = csv_path
        self.question = question
        self.mode = mode
        self.prompt_version = prompt_version
        self.run_id = uuid.uuid4().hex
        self.started_at = datetime.now(timezone.utc)
        self._started = time.perf_counter()
        self._steps: list[StepTiming] = []
        self._written = False

    @contextmanager
    def step(self, name: str, detail: str = "") -> Generator[None, None, None]:
        started = time.perf_counter()
        step_detail = detail
        try:
            yield
        except Exception as exc:
            step_detail = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000
            self._steps.append(StepTiming(name, elapsed_ms, step_detail))
            log.info("%s finished in %.1fms", name, elapsed_ms)

    def write(self, status: str) -> None:
        if self._written:
            return

        ended_at = datetime.now(timezone.utc)
        total_ms = (time.perf_counter() - self._started) * 1000
        rows = list(enumerate(self._steps, start=1))
        rows.append((len(rows) + 1, StepTiming("total_run", total_ms)))

        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with _TIMINGS_WRITE_LOCK:
            write_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
            with self.csv_path.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
                if write_header:
                    writer.writeheader()
                for order, timing in rows:
                    writer.writerow(
                        {
                            "run_id": self.run_id,
                            "started_at_utc": self.started_at.isoformat(),
                            "ended_at_utc": ended_at.isoformat(),
                            "question": self.question,
                            "mode": self.mode,
                            "status": status,
                            "prompt_version": self.prompt_version,
                            "step_order": order,
                            "step": timing.step,
                            "duration_ms": f"{timing.duration_ms:.3f}",
                            "detail": timing.detail,
                        }
                    )

        self._written = True
        log.info("Run %s recorded to %s in %.1fms", self.run_id, self.csv_path, total_ms)
