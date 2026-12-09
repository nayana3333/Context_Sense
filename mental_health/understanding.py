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
    "accha": "good",
    "acha": "good",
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
    "anxiety": (
        "anxious", "anxiety", "panic", "worry", "worried", "fear", "nervous", "ghabrahat",
        "scared", "afraid", "terrified", "overthink", "restless", "on edge",
    ),
    "low_mood": (
        "sad", "depressed", "depression", "hopeless", "worthless", "miserable", "empty", "crying", "udaas",
        "numb", "pointless", "unhappy", "tearful", "hate myself", "no energy",
    ),
    "stress": (
        "stress", "stressed", "overwhelm", "overwhelmed", "pressure", "burnout", "deadline", "tension",
        "exhausted", "burnt out", "overworked", "workload",
    ),
    "sleep": ("sleep", "insomnia", "awake", "nightmare", "neend", "sleepless"),
    "attention": ("focus", "concentrate", "distracted", "attention"),
    "social": ("lonely", "alone", "isolated", "relationship", "friend", "family"),
    "mood_variation": ("mania", "manic", "hypomanic", "mood swings", "high energy", "bipolar", "unstoppable", "euphoric"),
    "self_harm": ("kill myself", "end my life", "want to die", "hurt myself", "suicide", "self harm"),
    "positive_wellbeing": ("happy", "calm", "content", "fine", "good", "joyful", "khush", "great", "excited", "relaxed"),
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

# Requests addressed to an assistant about something else ("what is the weather", "write an email").
# They are matched as requests (at the start of the text), not as topic words, because everyday
# statements such as "the weather was lovely" are ordinary Normal-class text.
_REQUEST_LEAD_IN = r"^(?:(?:hey|hi|ok|okay|so|please)\s+)*(?:(?:can|could|would) you\s+)?(?:please\s+)?"
_OFF_TASK_REQUEST = re.compile(
    _REQUEST_LEAD_IN
    + r"(?:translate\b"
    + r"|(?:what(?:'s| is| are| was)|tell me|give me|show me|find me|write|draft|how (?:do i|to|can i))\b"
    + r"[^.?!]{0,60}?\b(?:weather|stock prices?|football scores?|recipe|capital of|python|javascript|code"
    + r"|e-?mail|essay|poem|cover letter))"
)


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


# Distinctive function words of common Latin-script languages. Words that are also English
# ("no", "me", "a", "on", "son") are left out on purpose, so English never scores as foreign.
_LATIN_LANGUAGE_WORDS = {
    "es": ("Spanish", "el los las una que muy estoy soy mucho pero porque desde hace puedo tengo siento como para por con mi tu nada todo cuando estoy triste"),
    "fr": ("French", "je tu les des une est très suis pas mais avec pour dans nous vous sens mon ma mes qui ne ai fait trop bien"),
    "de": ("German", "ich und nicht das ist mit ein eine mein mir bin fühle sehr aber auch kann schlafen heute"),
    "pt": ("Portuguese", "eu não estou muito uma você mas com está tenho sinto meu minha também"),
    "it": ("Italian", "io sono non molto che una mi sento ho ma anche perché il gli oggi"),
}
_FRENCH_ELISIONS = ("j'", "l'", "d'", "n'", "qu'", "c'", "m'", "t'", "s'")
_ENGLISH_FUNCTION_WORDS = frozenset(
    "the and to of is am are was were i im ive my me it that this have has had so but with for in on at be "
    "not dont cant feel feeling just very really all can about because when what you we they he she a an "
    "no do does did will would could should been being been into out up down today".split()
)  # fmt: skip
_LATIN_LANGUAGE_INDEX = {
    code: frozenset(words.split()) for code, (_name, words) in _LATIN_LANGUAGE_WORDS.items()
}


def _detect_latin_language(normalized: str) -> tuple[str, str] | None:
    """Return (code, name) when the text is clearly another Latin-script language, else None.

    A small stop-word vote rather than a language-ID model: it needs no dependency, is easy to
    audit, and only fires when foreign function words clearly outnumber English ones.
    """
    tokens = [token for token in normalized.split() if any(character.isalpha() for character in token)]
    if len(tokens) < 2:
        return None
    english = sum(token in _ENGLISH_FUNCTION_WORDS for token in tokens)
    best_code, best_hits = None, 0
    for code, vocabulary in _LATIN_LANGUAGE_INDEX.items():
        hits = sum(token in vocabulary for token in tokens)
        if code == "fr":
            hits += sum(token.startswith(_FRENCH_ELISIONS) for token in tokens)
        if hits > best_hits:
            best_code, best_hits = code, hits
    if best_code is None or best_hits < 2 or best_hits <= english or best_hits / len(tokens) < 0.25:
        return None
    return best_code, _LATIN_LANGUAGE_WORDS[best_code][0]


def _language(text: str, replacements: list[dict], normalized: str = "") -> dict:
    dominant = _dominant_non_latin_script(text)
    if dominant and dominant[1] >= _NON_LATIN_THRESHOLD:
        script, _share = dominant
        code, name = _SCRIPT_LANGUAGES.get(script, (script.lower(), f"{script.title()} script"))
        return {"code": code, "name": name, "confidence": 0.95, "supported": False}
    if replacements:
        confidence = min(0.95, 0.65 + len(replacements) * 0.06)
        return {"code": "hi-Latn", "name": "Hinglish", "confidence": round(confidence, 2), "supported": True}
    foreign = _detect_latin_language(normalized or _normalized(text))
    if foreign:
        return {"code": foreign[0], "name": foreign[1], "confidence": 0.8, "supported": False}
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
    system does not try to rewrite the prediction. It reports which cues are negated and which are
    affirmed, and the uncertainty layer withholds a label whose only lexical support is negated.
    """
    tokens = text.replace("'", "").split()
    negated, affirmed = [], []
    for cue in _NEGATABLE_CUES:
        position = find_cue(tokens, cue, inflect=cue in _INFLECTING_CUES)
        if position is None:
            continue
        (negated if is_negated(tokens, position, POLARITY_NEGATORS) else affirmed).append(cue)
    return {"detected": bool(negated), "cues": sorted(negated), "affirmed_cues": sorted(affirmed)}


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
    domain_hits = sum(1 for term in _DOMAIN_TERMS if _has_cue(tokens, term))
    # One word is never enough. Up to four words with no recognisable feeling or experience
    # ("oh my gosh") is not enough either: the models would be guessing. A short text that does
    # name a feeling ("I'm sad") is accepted; the short-text guardrail exists for exactly that.
    too_short = len(alpha_tokens) < 2 or (
        not themes and (len(alpha_tokens) < 3 or (len(alpha_tokens) <= 4 and domain_hits == 0))
    )
    unsupported_language = not language["supported"]
    # Only explicit requests for something else count as off-task. Everyday text with no
    # mental-health vocabulary is the Normal class, so it is classified, not rejected.
    out_of_domain = bool(_OFF_TASK_REQUEST.search(normalized))
    link_without_content = bool(re.search(r"https?://|www\.", text.lower())) and not themes

    reasons = []
    if too_short:
        reasons.append("too_little_context")
    if gibberish:
        reasons.append("repetitive_or_uninterpretable_text")
    if unsupported_language:
        reasons.append("unsupported_script_or_language")
    if out_of_domain:
        reasons.append("outside_mental_health_text_domain")
    if link_without_content:
        reasons.append("link_without_personal_content")

    clarity = 1.0
    clarity -= 0.35 if too_short else 0
    clarity -= 0.5 if gibberish else 0
    clarity -= 0.45 if unsupported_language else 0
    clarity -= 0.5 if out_of_domain else 0
    clarity -= 0.5 if link_without_content else 0
    return {
        "token_count": len(tokens),
        "clarity_score": round(max(0.0, clarity), 2),
        "out_of_domain": out_of_domain,
        "interpretable": not gibberish and not unsupported_language and not link_without_content,
        "reasons": reasons,
    }


def _clarification(quality: dict, themes: list[dict]) -> dict:
    if "unsupported_script_or_language" in quality["reasons"]:
        question = "Could you share this in English or Hinglish (Hindi written with English letters)?"
        required = True
    elif "repetitive_or_uninterpretable_text" in quality["reasons"]:
        question = "Could you rephrase that in a complete sentence and describe what you are feeling?"
        required = True
    elif "link_without_personal_content" in quality["reasons"]:
        question = "This looks like a link rather than a personal statement. What would you like to say about how you feel?"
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
    language = _language(text, replacements, normalized)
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


# Confidence bands come from the calibrated ensemble score. Held-out accuracy of the ensemble by
# score (4,697 rows shared by all models): >= 0.65 -> 0.93, 0.45-0.65 -> 0.66, < 0.45 -> 0.48.
# Below LOW_CONFIDENCE the label is closer to a coin flip than an answer, so it is withheld.
HIGH_CONFIDENCE = 0.65
LOW_CONFIDENCE = 0.45
_BANDS = ("low", "medium", "high")

# Which lexical theme supports each label. "Normal" and "Personality disorder" have no reliable
# single-theme signal, so negation never overrides them.
_LABEL_THEME = {
    "Anxiety": "anxiety",
    "Depression": "low_mood",
    "Stress": "stress",
    "Bipolar": "mood_variation",
}


def _negation_contradicts(label: str, understanding: dict) -> bool:
    """True when every lexical cue for the predicted label's theme is negated.

    "I don't feel anxious anymore" contains an anxiety cue, which bag-of-words style models read as
    evidence *for* Anxiety. When the only support for the label is negated, the label is withheld.
    """
    theme = _LABEL_THEME.get(label)
    negation = understanding.get("negation", {})
    if theme is None or not negation.get("detected"):
        return False
    theme_cues = set(THEME_CUES[theme])
    negated = theme_cues & set(negation.get("cues", []))
    affirmed = theme_cues & set(negation.get("affirmed_cues", []))
    return bool(negated) and not affirmed


def model_uncertainty(result: dict, understanding: dict) -> dict:
    """Describe uncertainty using calibrated score, margin, model agreement, negation and input quality."""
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
    negated = bool(understanding.get("negation", {}).get("detected"))
    if negated:
        reasons.append("negated_expression")
    contradicted = _negation_contradicts(result.get("label", ""), understanding)
    if contradicted:
        reasons.append("negation_contradicts_prediction")
    if top < LOW_CONFIDENCE:
        reasons.append("low_model_score")
    if margin < 0.1:
        reasons.append("small_top_two_margin")
    disagreement = agreement is not None and agreement < 2 / 3
    if disagreement:
        reasons.append("model_disagreement")

    abstain = (
        understanding["clarification"]["required_before_prediction"]
        or top < LOW_CONFIDENCE
        or contradicted
    )
    # Start from the score, then step down once if the models disagree or negation is present:
    # on held-out data both lower accuracy even at the same confidence.
    level = 2 if top >= HIGH_CONFIDENCE else 1 if top >= LOW_CONFIDENCE else 0
    if disagreement or negated:
        level -= 1
    confidence_band = "low" if abstain else _BANDS[max(level, 0)]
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
