"""Stage 5 backing store: Evaluation Store (Scores, Feedback, Ground Truth,
Evaluation Logs)."""

from __future__ import annotations

import config
from src.stores._json_utils import append_jsonl, read_jsonl


class EvaluationStore:
    def __init__(self) -> None:
        self._path = config.EVALUATION_STORE_PATH

    def log(self, record: dict) -> None:
        append_jsonl(self._path, record)

    def all_records(self) -> list[dict]:
        return read_jsonl(self._path)
