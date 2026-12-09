"""SQLite-backed, text-free product feedback persistence."""

from __future__ import annotations

import sqlite3
import time
from collections import OrderedDict
from contextlib import closing
from pathlib import Path
from threading import Lock

from .registry import LABELS

ALLOWED_REASONS = {None, "wrong_label", "unclear_explanation", "unsafe_response", "other"}


class RequestLedger:
    """Bounded memory of recently issued request ids.

    Feedback is only accepted for a prediction this service actually made, so the feedback table
    cannot be filled with arbitrary ids. Oldest ids are evicted first, so memory stays flat.
    """

    def __init__(self, capacity: int = 20_000):
        self.capacity = capacity
        self._lock = Lock()
        self._ids: OrderedDict[str, None] = OrderedDict()

    def remember(self, request_id: str) -> None:
        with self._lock:
            self._ids[request_id] = None
            self._ids.move_to_end(request_id)
            while len(self._ids) > self.capacity:
                self._ids.popitem(last=False)

    def __contains__(self, request_id: object) -> bool:
        with self._lock:
            return request_id in self._ids

    def __len__(self) -> int:
        with self._lock:
            return len(self._ids)


class FeedbackStore:
    def __init__(self, path: str):
        self.path = path
        self._lock = Lock()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=5)

    def _initialize(self) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL UNIQUE,
                    helpful INTEGER NOT NULL,
                    corrected_label TEXT,
                    reason_code TEXT,
                    created_at INTEGER NOT NULL
                )"""
            )

    @staticmethod
    def validate(corrected_label: str | None, reason_code: str | None) -> None:
        if corrected_label is not None and corrected_label not in LABELS:
            raise ValueError("corrected_label must be one of the supported labels")
        if reason_code not in ALLOWED_REASONS:
            raise ValueError("reason_code is not supported")

    def record(self, request_id: str, helpful: bool, corrected_label: str | None, reason_code: str | None) -> dict:
        self.validate(corrected_label, reason_code)
        with self._lock, closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT INTO feedback(request_id, helpful, corrected_label, reason_code, created_at) VALUES (?, ?, ?, ?, ?)",
                (request_id, int(helpful), corrected_label, reason_code, int(time.time())),
            )
        return {"accepted": True, "request_id": request_id, "input_text_stored": False}

    def summary(self) -> dict:
        with closing(self._connect()) as connection:
            total, helpful = connection.execute(
                "SELECT COUNT(*), COALESCE(SUM(helpful), 0) FROM feedback"
            ).fetchone()
            reasons = dict(
                connection.execute(
                    "SELECT reason_code, COUNT(*) FROM feedback WHERE reason_code IS NOT NULL GROUP BY reason_code"
                ).fetchall()
            )
            corrections = dict(
                connection.execute(
                    "SELECT corrected_label, COUNT(*) FROM feedback WHERE corrected_label IS NOT NULL GROUP BY corrected_label"
                ).fetchall()
            )
        return {
            "responses": total,
            "helpful": helpful,
            "helpful_rate": round(helpful / total, 4) if total else None,
            "reasons": reasons,
            "corrections_by_label": corrections,
            "privacy": "Feedback stores request IDs and structured ratings, never submitted text.",
        }
