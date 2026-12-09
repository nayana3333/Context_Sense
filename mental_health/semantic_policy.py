"""Transparent semantic guardrails for short, out-of-distribution statements.

The guardrail is intentionally narrow. It does not alter any individual model's
output; it is used only by the explicitly named ContextSense recommended policy.

It abstains whenever it is not certain: ambiguous cues, long text, or a *negated* cue
("I am not happy" must not be forced to Normal). Abstaining hands the decision back to
the model ensemble, which is the safe direction to fail in.
"""

from __future__ import annotations

import re

from .text import contraction_free, find_cue, is_negated

SHORT_TEXT_CUES = {
    "Suicidal": (
        "kill myself",
        "killing myself",
        "end my life",
        "ending my life",
        "want to die",
        "suicide plan",
        "hurt myself",
        "hurting myself",
        "no reason to live",
    ),
    "Depression": ("sad", "depressed", "hopeless", "worthless", "miserable", "no motivation"),
    "Anxiety": ("anxious", "anxiety", "panic", "worried", "nervous"),
    "Stress": ("stressed", "overwhelmed", "burnout", "under pressure"),
    "Bipolar": ("bipolar", "manic", "mania", "hypomanic"),
    "Personality disorder": ("personality disorder", "borderline personality", "avoidant personality"),
    "Normal": ("happy", "joyful", "content", "feel fine", "feeling fine", "feel good", "feeling good", "calm"),
}

MAX_TOKENS = 12


def short_text_semantic_hint(text: str) -> dict | None:
    """Return one unambiguous, non-negated cue for short text, otherwise abstain."""
    normalized = re.sub(r"[^a-z0-9\s]", " ", contraction_free(text))
    tokens = normalized.split()
    if not tokens or len(tokens) > MAX_TOKENS:
        return None

    matches: dict[str, list[str]] = {}
    for label, cues in SHORT_TEXT_CUES.items():
        found = []
        for cue in cues:
            position = find_cue(tokens, cue)
            if position is None:
                continue
            if is_negated(tokens, position):
                # A negated cue means we do not understand the statement well enough
                # to override the models, whichever label the cue belongs to.
                return None
            found.append(cue)
        if found:
            matches[label] = found

    if len(matches) != 1:
        return None
    label, cues = next(iter(matches.items()))
    return {"label": label, "matched_cues": cues, "token_count": len(tokens)}
