"""Privacy-conscious, derived-only conversational context."""

from __future__ import annotations

import time
import uuid
from collections import Counter
from threading import Lock


class ConversationStore:
    """Keep short-lived derived signals; raw user statements are never stored."""

    def __init__(self, ttl_seconds: int = 1800, max_turns: int = 8, max_sessions: int = 5_000):
        self.ttl_seconds = ttl_seconds
        self.max_turns = max_turns
        self.max_sessions = max_sessions
        self._lock = Lock()
        self._sessions: dict[str, dict] = {}

    def create(self) -> dict:
        session_id = uuid.uuid4().hex
        now = time.time()
        with self._lock:
            self._prune(now)
            # Hard cap: every page load creates a session, so evict the least recently used when full.
            while len(self._sessions) >= self.max_sessions:
                oldest = min(self._sessions, key=lambda key: self._sessions[key]["updated_at"])
                del self._sessions[oldest]
            self._sessions[session_id] = {"created_at": now, "updated_at": now, "turns": []}
        return {"session_id": session_id, "expires_in_seconds": self.ttl_seconds, "raw_text_stored": False}

    def _prune(self, now: float) -> None:
        expired = [key for key, value in self._sessions.items() if now - value["updated_at"] > self.ttl_seconds]
        for key in expired:
            self._sessions.pop(key, None)

    def add_turn(self, session_id: str, result: dict) -> dict | None:
        if not session_id:
            return None
        now = time.time()
        with self._lock:
            self._prune(now)
            session = self._sessions.get(session_id)
            if session is None:
                return None
            understanding = result.get("understanding", {})
            session["turns"].append(
                {
                    "label": result.get("label"),
                    "confidence_band": result.get("uncertainty", {}).get("confidence_band"),
                    "themes": [item["theme"] for item in understanding.get("themes", [])],
                    "language": understanding.get("language", {}).get("name"),
                    "high_risk_language": result.get("safety", {}).get("high_risk_language", False),
                }
            )
            session["turns"] = session["turns"][-self.max_turns :]
            session["updated_at"] = now
            return self._summary(session["turns"])

    def get(self, session_id: str) -> dict | None:
        now = time.time()
        with self._lock:
            self._prune(now)
            session = self._sessions.get(session_id)
            if session is None:
                return None
            return self._summary(session["turns"])

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    @staticmethod
    def _summary(turns: list[dict]) -> dict:
        theme_counts = Counter(theme for turn in turns for theme in turn["themes"])
        label_counts = Counter(turn["label"] for turn in turns if turn["label"])
        return {
            "turn_count": len(turns),
            "recurring_themes": [theme for theme, count in theme_counts.most_common(3) if count >= 2],
            "recent_labels": [turn["label"] for turn in turns[-3:] if turn["label"]],
            "most_common_label": label_counts.most_common(1)[0][0] if label_counts else None,
            "safety_flag_seen": any(turn["high_risk_language"] for turn in turns),
            "raw_text_stored": False,
        }
