"""Stage 6 backing store: Feedback Store (Human Feedback, Corrections,
Overrides)."""

from __future__ import annotations

import config
from src.stores._json_utils import append_jsonl, read_jsonl


class FeedbackStore:
    def __init__(self) -> None:
        self._path = config.FEEDBACK_STORE_PATH

    def log(self, record: dict) -> None:
        append_jsonl(self._path, record)

    def all_records(self) -> list[dict]:
        return read_jsonl(self._path)
