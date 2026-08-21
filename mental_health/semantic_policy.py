"""Transparent semantic guardrails for short, out-of-distribution statements.

The guardrail is intentionally narrow. It does not alter any individual model's
output; it is used only by the explicitly named ContextSense recommended policy.
"""

from __future__ import annotations

import re

SHORT_TEXT_CUES = {
    "Suicidal": (
        "kill myself",
        "end my life",
        "want to die",
        "suicide plan",
        "hurt myself",
        "no reason to live",
    ),
    "Depression": ("sad", "depressed", "hopeless", "worthless", "miserable", "no motivation"),
    "Anxiety": ("anxious", "anxiety", "panic", "worried", "nervous"),
    "Stress": ("stressed", "overwhelmed", "burnout", "under pressure"),
    "Bipolar": ("bipolar", "manic", "mania", "hypomanic"),
    "Personality disorder": ("personality disorder", "borderline personality", "avoidant personality"),
    "Normal": ("happy", "joyful", "content", "feel fine", "feeling fine", "feel good", "feeling good", "calm"),
}


def short_text_semantic_hint(text: str) -> dict | None:
    """Return one unambiguous cue for short text, otherwise abstain."""
    normalized = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    tokens = normalized.split()
    if not tokens or len(tokens) > 12:
        return None

    matches: dict[str, list[str]] = {}
    padded = f" {normalized} "
    for label, cues in SHORT_TEXT_CUES.items():
        found = []
        for cue in cues:
            if f" {cue} " in padded:
                found.append(cue)
        if found:
            matches[label] = found

    if len(matches) != 1:
        return None
    label, cues = next(iter(matches.items()))
    return {"label": label, "matched_cues": cues, "token_count": len(tokens)}
