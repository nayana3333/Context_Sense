"""Small, dependency-free text helpers shared by safety, understanding and policy code."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

# Phones and word processors replace straight quotes with typographic ones. Without
# folding them back, "I’m suicidal" would not match a pattern written for "I'm suicidal".
_QUOTE_TABLE = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "ʼ": "'",
        "′": "'",
        "“": '"',
        "”": '"',
        "„": '"',
    }
)

_WHITESPACE = re.compile(r"\s+")


def normalize_unicode(text: str) -> str:
    """NFKC-normalise, fold typographic quotes and collapse whitespace.

    Never lower-cases and never removes letters, so it is safe to run on raw input
    before any other analysis.
    """
    folded = unicodedata.normalize("NFKC", str(text)).translate(_QUOTE_TABLE)
    return _WHITESPACE.sub(" ", folded).strip()


def contraction_free(text: str) -> str:
    """Lower-case and drop apostrophes so "don't" and "dont" compare equal."""
    return normalize_unicode(text).lower().replace("'", "")


# Apostrophes are stripped before matching, so "don't" arrives as "dont".
NEGATORS = frozenset(
    {
        "not", "no", "never", "dont", "didnt", "doesnt", "cant", "cannot", "wont", "isnt", "wasnt",
        "arent", "werent", "aint", "hardly", "barely", "without", "nothing", "neither", "nor",
    }
)  # fmt: skip
# Narrower set used only for the "negated expression" uncertainty signal. Modal negations such as
# "can't stop worrying" do not flip the feeling, so they must not be reported as negated.
POLARITY_NEGATORS = frozenset(
    {"not", "no", "never", "dont", "didnt", "doesnt", "isnt", "wasnt", "arent", "werent", "aint", "neither", "nor"}
)  # fmt: skip
NEGATION_WINDOW = 3

# Function words that carry almost no meaning on their own. Negators are deliberately absent:
# "not" is exactly the word an explanation must not hide.
STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "so", "of", "to", "in", "on", "at", "by", "for", "with",
        "from", "as", "is", "am", "are", "was", "were", "be", "been", "being", "i", "me", "my", "mine", "we",
        "our", "you", "your", "he", "she", "it", "its", "they", "them", "their", "this", "that", "these",
        "those", "have", "has", "had", "do", "does", "did", "will", "would", "can", "could", "just", "very",
        "s", "t", "m", "ve", "ll", "d", "re",
    }
)  # fmt: skip


@lru_cache(maxsize=512)
def cue_forms(cue: str) -> frozenset[str]:
    """The word and its regular inflections: ``worry`` -> worries, worried, worrying, worryingly...

    Deliberately small and rule-based rather than a stemmer. A stemmer would also conflate unrelated
    words ("content" / "contention"); an explicit suffix list cannot.
    """
    forms = {cue}
    forms.update(cue + suffix for suffix in ("s", "es", "ed", "d", "ing", "ly", "ness"))
    if cue.endswith("y"):
        forms.update(cue[:-1] + suffix for suffix in ("ies", "ied", "ily", "iness"))
    if cue.endswith("e"):
        forms.add(cue[:-1] + "ing")
    if cue.endswith("c"):
        forms.update({cue + "ked", cue + "king"})
    return frozenset(forms)


def find_cue(tokens: list[str], cue: str, inflect: bool = False) -> int | None:
    """Return the token index where the (possibly multi-word) ``cue`` starts, or None.

    With ``inflect=True`` a single-word cue also matches its regular inflections (see ``cue_forms``).
    Multi-word cues always match exactly.
    """
    cue_tokens = cue.split()
    width = len(cue_tokens)
    if width == 1 and inflect:
        accepted = cue_forms(cue)
        return next((index for index, token in enumerate(tokens) if token in accepted), None)
    for start in range(len(tokens) - width + 1):
        if tokens[start : start + width] == cue_tokens:
            return start
    return None


def is_negated(tokens: list[str], start: int, negators: frozenset[str] = NEGATORS) -> bool:
    """True when a negator appears within NEGATION_WINDOW tokens before ``start``."""
    return any(token in negators for token in tokens[max(0, start - NEGATION_WINDOW) : start])
