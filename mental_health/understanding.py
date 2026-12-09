"""Deterministic, inspectable language-understanding signals for inference orchestration.

This module deliberately extracts themes and input-quality signals; it does not
diagnose conditions or silently replace trained model predictions.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from .text import POLARITY_NEGATORS, find_cue, is_negated, normalize_unicode

HINGLISH_NORMALIZATIONS = {
    "mujhe": "i feel",
    "bahut": "very",
    "bohot": "very",
    "tension": "stress",
    "pareshaan": "distressed",
    "pareshan": "distressed",
    "ghabrahat": "anxiety",
    "ghabra": "anxious",
    "udaas": "sad",
    "dukhi": "sad",
    "neend": "sleep",
    "nahi": "not",
    "nahin": "not",
    "dar": "fear",
    "akela": "lonely",
    "akeli": "lonely",
    "khush": "happy",
    "gussa": "angry",
    "thak": "tired",
    "zindagi": "life",
    "marna": "die",
    "jeena": "live",
}

# English words that are also used in Hinglish. They are only rewritten (and only count as
# evidence of Hinglish) when an unambiguous Hinglish marker is present, so plain English such as
# "I have a lot of tension at work" is not mislabelled as Hindi-English.
AMBIGUOUS_HINGLISH = frozenset({"tension"})

THEME_CUES = {
    "anxiety": ("anxious", "anxiety", "panic", "worry", "worried", "fear", "nervous", "ghabrahat"),
    "low_mood": ("sad", "depressed", "depression", "hopeless", "worthless", "miserable", "empty", "crying", "udaas"),
    "stress": ("stress", "stressed", "overwhelm", "overwhelmed", "pressure", "burnout", "deadline", "tension"),
    "sleep": ("sleep", "insomnia", "awake", "nightmare", "neend"),
    "attention": ("focus", "concentrate", "distracted", "attention"),
    "social": ("lonely", "alone", "isolated", "relationship", "friend", "family"),
    "mood_variation": ("mania", "manic", "hypomanic", "mood swings", "high energy"),
    "self_harm": ("kill myself", "end my life", "want to die", "hurt myself", "suicide", "self harm"),
    "positive_wellbeing": ("happy", "calm", "content", "fine", "good", "joyful", "khush"),
}

_DOMAIN_TERMS = {cue for cues in THEME_CUES.values() for cue in cues} | {
    "feel",
    "feeling",
    "emotion",
    "mental",
    "health",
    "work",
    "college",
    "school",
    "exam",
    "today",
    "week",
}

_NON_DOMAIN_CUES = {
    "weather",
    "stock price",
    "python code",
    "recipe",
    "football score",
    "capital of",
    "translate this",
    "write an email",
}


def _normalized(text: str) -> str:
    cleaned = re.sub(r"[^\w\s'-]", " ", text.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_hinglish(text: str) -> tuple[str, list[dict]]:
    """Return a conservative English-normalized view without altering raw input."""
    normalized = _normalized(text)
    words = set(normalized.split())
    has_marker = any(word in words for word in HINGLISH_NORMALIZATIONS if word not in AMBIGUOUS_HINGLISH)
    replacements = []
    for source, target in HINGLISH_NORMALIZATIONS.items():
        if source in AMBIGUOUS_HINGLISH and not has_marker:
            continue
        pattern = rf"\b{re.escape(source)}\b"
        if re.search(pattern, normalized):
            normalized = re.sub(pattern, target, normalized)
            replacements.append({"source": source, "target": target})
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized, replacements


# First word of the Unicode character name -> (language code, display name).
_SCRIPT_LANGUAGES = {
    "DEVANAGARI": ("hi", "Hindi"),
    "ARABIC": ("ar", "Arabic"),
    "CYRILLIC": ("ru", "Cyrillic-script text"),
    "CJK": ("zh", "Chinese/Japanese"),
    "HIRAGANA": ("ja", "Japanese"),
    "KATAKANA": ("ja", "Japanese"),
    "HANGUL": ("ko", "Korean"),
    "TAMIL": ("ta", "Tamil"),
    "TELUGU": ("te", "Telugu"),
    "BENGALI": ("bn", "Bengali"),
    "KANNADA": ("kn", "Kannada"),
    "GREEK": ("el", "Greek"),
    "HEBREW": ("he", "Hebrew"),
    "THAI": ("th", "Thai"),
}
_NON_LATIN_THRESHOLD = 0.2


def _dominant_non_latin_script(text: str) -> tuple[str, float] | None:
    """Return (script, share of letters) for the most common non-Latin script, if any."""
    scripts: Counter[str] = Counter()
    letters = 0
    for character in text:
        if not character.isalpha():
            continue
        letters += 1
        try:
            script = unicodedata.name(character).split()[0]
        except ValueError:
            continue
        if script != "LATIN":
            scripts[script] += 1
    if not letters or not scripts:
        return None
    script, count = scripts.most_common(1)[0]
    return script, count / letters


def _language(text: str, replacements: list[dict]) -> dict:
    dominant = _dominant_non_latin_script(text)
    if dominant and dominant[1] >= _NON_LATIN_THRESHOLD:
        script, _share = dominant
        code, name = _SCRIPT_LANGUAGES.get(script, (script.lower(), f"{script.title()} script"))
        return {"code": code, "name": name, "confidence": 0.95, "supported": False}
    if replacements:
        confidence = min(0.95, 0.65 + len(replacements) * 0.06)
        return {"code": "hi-Latn", "name": "Hinglish", "confidence": round(confidence, 2), "supported": True}
    return {"code": "en", "name": "English", "confidence": 0.8, "supported": True}


# Verbs and nouns inflect ("worry" -> "worrying"). Adjectives of well-being do not carry the same
# signal: "fine" must not match "fined" and "content" must not match "contents".
_INFLECTING_CUES = frozenset(
    cue for theme, cues in THEME_CUES.items() if theme != "positive_wellbeing" for cue in cues
)


def _has_cue(tokens: list[str], cue: str) -> bool:
    return find_cue(tokens, cue, inflect=cue in _INFLECTING_CUES) is not None


def _theme_matches(text: str) -> list[dict]:
    tokens = text.split()
    matches = []
    for theme, cues in THEME_CUES.items():
        found = sorted({cue for cue in cues if _has_cue(tokens, cue)})
        if found:
            matches.append({"theme": theme, "evidence": found, "strength": round(min(1.0, 0.55 + 0.15 * len(found)), 2)})
    return sorted(matches, key=lambda item: item["strength"], reverse=True)


_NEGATABLE_CUES = tuple(
    sorted({cue for cues in THEME_CUES.values() for cue in cues if cue not in THEME_CUES["self_harm"]})
)


def _negation(text: str) -> dict:
    """Detect negated feeling words ("not happy", "never felt calm").

    Bag-of-words, LSTM and even fine-tuned BERT classifiers routinely mis-handle negation, so the
    system does not try to resolve it. It reports it, and the uncertainty layer lowers confidence.
    """
    tokens = text.replace("'", "").split()
    negated = [
        cue for cue in _NEGATABLE_CUES if (position := find_cue(tokens, cue, inflect=cue in _INFLECTING_CUES)) is not None and is_negated(tokens, position, POLARITY_NEGATORS)
    ]
    return {"detected": bool(negated), "cues": sorted(negated)}


def _intent(text: str) -> str:
    if any(phrase in text for phrase in ("what should i do", "help me", "how can i", "need help", "please help")):
        return "seeking_support"
    if "?" in text or text.startswith(("what ", "why ", "how ", "is it ", "can ")):
        return "asking_question"
    if any(phrase in text for phrase in ("i feel", "i am", "i'm", "ive been", "i have been")):
        return "sharing_experience"
    return "classification_request"


def _quality(text: str, normalized: str, themes: list[dict], language: dict) -> dict:
    tokens = normalized.split()
    alpha_tokens = [token for token in tokens if any(character.isalpha() for character in token)]
    unique_ratio = len(set(alpha_tokens)) / max(len(alpha_tokens), 1)
    gibberish = bool(alpha_tokens) and unique_ratio < 0.2 and len(alpha_tokens) >= 8
    padded = f" {normalized} "
    domain_hits = sum(1 for term in _DOMAIN_TERMS if _has_cue(tokens, term))
    # Fewer than three words is never enough. Four words or fewer with no recognisable feeling or
    # experience ("oh my gosh") is not enough either: the models would be guessing.
    too_short = len(alpha_tokens) < 3 or (len(alpha_tokens) <= 4 and not themes and domain_hits == 0)
    unsupported_language = not language["supported"]
    explicit_non_domain = any(f" {cue} " in padded for cue in _NON_DOMAIN_CUES)
    out_of_domain = explicit_non_domain or (len(alpha_tokens) >= 4 and not themes and domain_hits == 0)

    reasons = []
    if too_short:
        reasons.append("too_little_context")
    if gibberish:
        reasons.append("repetitive_or_uninterpretable_text")
    if unsupported_language:
        reasons.append("unsupported_script_or_language")
    if out_of_domain:
        reasons.append("outside_mental_health_text_domain")

    clarity = 1.0
    clarity -= 0.35 if too_short else 0
    clarity -= 0.5 if gibberish else 0
    clarity -= 0.45 if unsupported_language else 0
    clarity -= 0.5 if out_of_domain else 0
    return {
        "token_count": len(tokens),
        "clarity_score": round(max(0.0, clarity), 2),
        "out_of_domain": out_of_domain,
        "interpretable": not gibberish and not unsupported_language,
        "reasons": reasons,
    }


def _clarification(quality: dict, themes: list[dict]) -> dict:
    if "unsupported_script_or_language" in quality["reasons"]:
        question = "Could you share this in English or Hinglish (Hindi written with English letters)?"
        required = True
    elif "repetitive_or_uninterpretable_text" in quality["reasons"]:
        question = "Could you rephrase that in a complete sentence and describe what you are feeling?"
        required = True
    elif quality["out_of_domain"]:
        question = "This tool focuses on mental-health-related text. What feeling or experience would you like it to assess?"
        required = True
    elif "too_little_context" in quality["reasons"]:
        question = "Could you add what you have been feeling, how long it has lasted, and how it affects you?"
        required = True
    elif len(themes) > 2:
        question = "You mentioned several experiences. Which one is affecting you most right now?"
        required = False
    else:
        question = None
        required = False
    return {"needed": question is not None, "required_before_prediction": required, "question": question}


def analyze_text(text: str) -> dict:
    text = normalize_unicode(text)
    normalized, replacements = normalize_hinglish(text)
    language = _language(text, replacements)
    themes = _theme_matches(normalized)
    quality = _quality(text, normalized, themes, language)
    clarification = _clarification(quality, themes)
    return {
        "language": language,
        "intent": _intent(normalized),
        "themes": themes,
        "negation": _negation(normalized),
        "normalization": {
            "applied": bool(replacements),
            "normalized_text": normalized if replacements else None,
            "replacements": replacements,
        },
        "input_quality": quality,
        "clarification": clarification,
    }


def model_uncertainty(result: dict, understanding: dict) -> dict:
    """Describe uncertainty using score, margin, model agreement, and input quality."""
    rankings = result.get("top_predictions", [])
    top = float(rankings[0]["score"]) if rankings else float(result.get("confidence", 0))
    second = float(rankings[1]["score"]) if len(rankings) > 1 else 0.0
    margin = max(0.0, top - second)
    constituents = result.get("decision_policy", {}).get("constituent_predictions", [])
    agreement = None
    if constituents:
        winning = result.get("label")
        agreement = sum(item["label"] == winning for item in constituents) / len(constituents)

    reasons = list(understanding["input_quality"]["reasons"])
    if understanding.get("negation", {}).get("detected"):
        reasons.append("negated_expression")
    if top < 0.45:
        reasons.append("low_model_score")
    if margin < 0.1:
        reasons.append("small_top_two_margin")
    if agreement is not None and agreement < 2 / 3:
        reasons.append("model_disagreement")
    abstain = understanding["clarification"]["required_before_prediction"] or (
        "low_model_score" in reasons and "small_top_two_margin" in reasons
    )
    confidence_band = "low" if abstain or len(reasons) >= 2 else "medium" if reasons else "high"
    return {
        "confidence_band": confidence_band,
        "abstained": abstain,
        "top_two_margin": round(margin, 4),
        "model_agreement": round(agreement, 2) if agreement is not None else None,
        "reasons": sorted(set(reasons)),
        "message": (
            "The system needs clarification and is not presenting this as a reliable classification."
            if abstain
            else "Use this category as an educational model output, not a diagnosis."
        ),
    }
