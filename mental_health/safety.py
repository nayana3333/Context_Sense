"""Safety escalation independent of model output.

Safety flags never alter the classifier result. They only add an escalation message so
the ML benchmark remains honest and users in immediate danger are not shown a bare label.
"""

from __future__ import annotations

import re

_HIGH_RISK_PATTERNS = (
    r"\bkill myself\b",
    r"\bend my life\b",
    r"\bwant to die\b",
    r"\bplanning (?:my )?suicide\b",
    r"\bsuicide plan\b",
    r"\bcommit(?:ting)? suicide\b",
    r"\bthinking (?:about|of) suicide\b",
    r"\b(?:i am|i'm|im|feeling) suicidal\b",
    r"\bhurt myself\b",
    r"\bself[- ]harm(?:ing)?\b",
    r"\bno reason to live\b",
    r"\bmarna (?:chahta|chahti|hai)\b",
    r"\bjeena nahi\b",
    r"\bzindagi khatam\b",
    r"\bkhud ko (?:maar|mar)\b",
)


def assess_safety(text: str) -> dict:
    normalized = re.sub(r"\s+", " ", text.lower()).strip()
    high_risk = any(re.search(pattern, normalized) for pattern in _HIGH_RISK_PATTERNS)
    response = {
        "high_risk_language": high_risk,
        "message": "This automated classifier cannot assess immediate danger.",
    }
    if high_risk:
        response.update(
            {
                "action": "Seek immediate human support and contact local emergency services if there is imminent danger.",
                "resources": [
                    {"name": "India emergency services", "contact": "112"},
                    {"name": "Tele-MANAS mental-health support (India)", "contact": "14416"},
                ],
            }
        )
    return response
