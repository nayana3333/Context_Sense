"""Safety escalation independent of model output.

Safety flags never alter the classifier result. They only add an escalation message so
the ML benchmark remains honest and users in immediate danger are not shown a bare label.

The matcher is deliberately over-inclusive: it is a phrase list, not an intent model, so a
false positive (showing support information to someone who did not need it) is far cheaper
than a false negative. Negation is therefore *not* used to suppress a match.
"""

from __future__ import annotations

import re

from .text import contraction_free

_HIGH_RISK_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        r"\bkill(?:ing)? myself\b",
        r"\bend(?:ing)? my (?:own )?life\b",
        r"\btake my (?:own )?life\b",
        r"\bend it all\b",
        r"\bwant to die\b",
        r"\bwish i (?:was|were) dead\b",
        r"\bbetter off dead\b",
        r"\bplanning (?:my )?suicide\b",
        r"\bsuicide plan\b",
        r"\bcommit(?:ting)? suicide\b",
        r"\bthinking (?:about|of) suicide\b",
        r"\b(?:i have|having|ive had|i had) suicidal (?:thoughts|ideation)\b",
        r"\b(?:i am|im|feeling|feel) suicidal\b",
        r"\bhurt(?:ing)? myself\b",
        r"\bcut(?:ting)? myself\b",
        r"\bself[- ]?harm(?:ing)?\b",
        r"\bno reason to live\b",
        r"\b(?:dont|do not) want to (?:live|be alive|exist)\b",
        # Passive ideation ("I don't want to be here anymore") and being a burden
        r"\b(?:dont|do not) want to (?:be here|be around|wake up)(?: anymore| any more)?\b",
        r"\b(?:wish|hope) (?:i|that i) (?:dont|do not|never|wouldnt|would not) wake up\b",
        r"\bwish i (?:could )?(?:just )?(?:disappear|never (?:existed|woke up|was born))\b",
        r"\bbetter off without me\b",
        r"\b(?:no ?one|nobody) would (?:even )?miss me\b",
        r"\b(?:cant|cannot) go on\b",
        # Named methods
        r"\b(?:hang|shoot|drown|poison|stab|strangle|suffocate)(?:ing)? myself\b(?! in the foot)",
        r"\bslit(?:ting)? my wrists?\b",
        r"\bjump(?:ing)? (?:off|from) (?:a |the |my )?(?:bridge|roof|building|balcony|cliff)\b",
        r"\bkms\b",
        # About someone else: the support information is as useful to the person trying to help
        r"\bkill(?:ing)? (?:him|her|them)sel(?:f|ves)\b",
        r"\b(?:wants?|wanted|planning|trying) to (?:die|end (?:his|her|their) (?:own )?life|commit suicide)\b",
        r"\b(?:he|she|they) (?:is|are|was|were) suicidal\b",
        # Hinglish (romanised Hindi)
        r"\bmarna (?:chahta|chahti|hai)\b",
        r"\bjeena nahi\b",
        r"\bzindagi khatam\b",
        r"\bkhud ko (?:maar|mar)\b",
        r"\bmar ja(?:a)?na (?:chahta|chahti|hai)\b",
        r"\bsuicide kar(?:na|ne|lunga|lungi)\b",
    )
)


def assess_safety(text: str) -> dict:
    normalized = contraction_free(text)
    high_risk = any(pattern.search(normalized) for pattern in _HIGH_RISK_PATTERNS)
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
