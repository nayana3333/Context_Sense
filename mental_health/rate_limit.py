"""Small in-process fixed-window limiter suitable for a single demo instance."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from threading import Lock


class RateLimiter:
    def __init__(self, limit: int = 60, window_seconds: int = 60):
        self.limit = limit
        self.window_seconds = window_seconds
        self._lock = Lock()
        self._events: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> dict:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            events = self._events[key]
            while events and events[0] <= cutoff:
                events.popleft()
            allowed = len(events) < self.limit
            if allowed:
                events.append(now)
            reset = max(0, int(self.window_seconds - (now - events[0]))) if events else self.window_seconds
            return {"allowed": allowed, "remaining": max(0, self.limit - len(events)), "reset_seconds": reset}
