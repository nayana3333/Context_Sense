"""Privacy-preserving in-process operational metrics."""

from __future__ import annotations

import math
from collections import Counter
from threading import Lock


class Telemetry:
    _baseline = {
        "Normal": 16351 / 53043,
        "Depression": 15404 / 53043,
        "Suicidal": 10653 / 53043,
        "Anxiety": 3888 / 53043,
        "Bipolar": 2877 / 53043,
        "Stress": 2669 / 53043,
        "Personality disorder": 1201 / 53043,
    }

    def __init__(self):
        self._lock = Lock()
        self._requests = 0
        self._errors = 0
        self._latency_total = 0.0
        self._models = Counter()
        self._labels = Counter()
        self._languages = Counter()
        self._confidence_bands = Counter()
        self._abstentions = 0
        self._out_of_domain = 0
        self._assistant_requests = 0
        self._assistant_errors = 0
        self._assistant_latency_total = 0.0
        self._assistant_tokens = 0
        self._assistant_cost = 0.0

    def record(
        self,
        model: str,
        label: str | None,
        latency_ms: float,
        *,
        success: bool,
        language: str | None = None,
        confidence_band: str | None = None,
        abstained: bool = False,
        out_of_domain: bool = False,
    ) -> None:
        # Deliberately does not accept or retain user text.
        with self._lock:
            self._requests += 1
            self._latency_total += float(latency_ms)
            self._models[model] += 1
            if label:
                self._labels[label] += 1
            if language:
                self._languages[language] += 1
            if confidence_band:
                self._confidence_bands[confidence_band] += 1
            self._abstentions += int(abstained)
            self._out_of_domain += int(out_of_domain)
            if not success:
                self._errors += 1

    def record_assistant(self, latency_ms: float, *, success: bool, usage: dict | None = None) -> None:
        with self._lock:
            self._assistant_requests += 1
            self._assistant_latency_total += float(latency_ms)
            if not success:
                self._assistant_errors += 1
            if usage:
                self._assistant_tokens += int(usage.get("total_tokens") or 0)
                self._assistant_cost += float(usage.get("cost") or 0)

    def snapshot(self) -> dict:
        with self._lock:
            average = self._latency_total / self._requests if self._requests else 0.0
            prediction_count = sum(self._labels.values())
            psi = None
            drift_status = "insufficient_data"
            if prediction_count >= 30:
                psi = 0.0
                for label, expected in self._baseline.items():
                    observed = max(self._labels[label] / prediction_count, 0.0001)
                    psi += (observed - expected) * math.log(observed / expected)
                psi = round(psi, 4)
                drift_status = "alert" if psi >= 0.25 else "watch" if psi >= 0.1 else "stable"
            return {
                "requests": self._requests,
                "errors": self._errors,
                "average_latency_ms": round(average, 2),
                "requests_by_model": dict(self._models),
                "predictions_by_label": dict(self._labels),
                "requests_by_language": dict(self._languages),
                "confidence_bands": dict(self._confidence_bands),
                "abstentions": self._abstentions,
                "out_of_domain_requests": self._out_of_domain,
                "assistant": {
                    "requests": self._assistant_requests,
                    "errors": self._assistant_errors,
                    "average_latency_ms": round(
                        self._assistant_latency_total / self._assistant_requests, 2
                    )
                    if self._assistant_requests
                    else 0.0,
                    "total_tokens": self._assistant_tokens,
                    "estimated_cost": round(self._assistant_cost, 6),
                },
                "distribution_drift": {
                    "method": "population_stability_index",
                    "psi": psi,
                    "status": drift_status,
                    "minimum_samples": 30,
                    "warning": "Operational signal only; investigate before retraining.",
                },
                "privacy": "Input text is not retained by telemetry.",
            }
