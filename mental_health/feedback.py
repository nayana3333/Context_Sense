"""SQLite-backed, text-free product feedback persistence."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from threading import Lock

from .registry import LABELS


class FeedbackStore:
    def __init__(self, path: str):
        self.path = path
        self._lock = Lock()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self):
        return sqlite3.connect(self.path, timeout=5)

    def _initialize(self) -> None:
        with self._connect() as connection:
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

    def record(self, request_id: str, helpful: bool, corrected_label: str | None, reason_code: str | None) -> dict:
        if corrected_label is not None and corrected_label not in LABELS:
            raise ValueError("corrected_label must be one of the supported labels")
        allowed_reasons = {None, "wrong_label", "unclear_explanation", "unsafe_response", "other"}
        if reason_code not in allowed_reasons:
            raise ValueError("reason_code is not supported")
        with self._lock, self._connect() as connection:
            connection.execute(
                "INSERT INTO feedback(request_id, helpful, corrected_label, reason_code, created_at) VALUES (?, ?, ?, ?, ?)",
                (request_id, int(helpful), corrected_label, reason_code, int(time.time())),
            )
        return {"accepted": True, "request_id": request_id, "input_text_stored": False}

    def summary(self) -> dict:
        with self._connect() as connection:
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
