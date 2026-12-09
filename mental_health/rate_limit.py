"""Small in-process sliding-window limiter suitable for a single demo instance."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from threading import Lock

_SWEEP_EVERY = 500  # calls between sweeps of idle clients


class RateLimiter:
    def __init__(self, limit: int = 60, window_seconds: int = 60):
        self.limit = limit
        self.window_seconds = window_seconds
        self._lock = Lock()
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._calls = 0

    def _sweep(self, cutoff: float) -> None:
        """Forget clients with no recent requests so memory does not grow with every visitor ever seen."""
        for key in [key for key, events in self._events.items() if not events or events[-1] <= cutoff]:
            del self._events[key]

    def check(self, key: str) -> dict:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            self._calls += 1
            if self._calls % _SWEEP_EVERY == 0:
                self._sweep(cutoff)
            events = self._events[key]
            while events and events[0] <= cutoff:
                events.popleft()
            allowed = len(events) < self.limit
            if allowed:
                events.append(now)
            reset = max(0, int(self.window_seconds - (now - events[0]))) if events else self.window_seconds
            return {"allowed": allowed, "remaining": max(0, self.limit - len(events)), "reset_seconds": reset}

    def tracked_clients(self) -> int:
        with self._lock:
            return len(self._events)
