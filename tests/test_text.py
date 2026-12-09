from mental_health.text import (
    NEGATION_WINDOW,
    POLARITY_NEGATORS,
    contraction_free,
    cue_forms,
    find_cue,
    is_negated,
    normalize_unicode,
)


def test_normalize_unicode_folds_curly_quotes_and_whitespace():
    assert normalize_unicode("I’m   so tired\n\tand “done”") == "I'm so tired and \"done\""


def test_contraction_free_drops_apostrophes_and_lowercases():
    assert contraction_free("I’m Can't") == "im cant"


def test_cue_forms_cover_regular_inflections():
    assert {"worries", "worried", "worrying"} <= cue_forms("worry")
    assert {"overwhelms", "overwhelmed", "overwhelming"} <= cue_forms("overwhelm")
    assert {"panicked", "panicking"} <= cue_forms("panic")
    assert "deadlines" in cue_forms("deadline")


def test_find_cue_matches_exactly_by_default_and_inflected_on_request():
    tokens = "deadlines are overwhelming".split()
    assert find_cue(tokens, "deadline") is None
    assert find_cue(tokens, "deadline", inflect=True) == 0
    assert find_cue(tokens, "overwhelm", inflect=True) == 2


def test_find_cue_never_matches_substrings_of_other_words():
    assert find_cue("he was fined for the define".split(), "fine") is None
    assert find_cue("a sadder crusade".split(), "sad") is None


def test_find_cue_handles_multi_word_cues():
    assert find_cue("i do not want to die".split(), "want to die") == 3
    assert find_cue("want die to".split(), "want to die") is None


def test_negation_window_is_bounded():
    tokens = "not once in a while am i anxious".split()
    position = find_cue(tokens, "anxious")
    assert position is not None
    assert not is_negated(tokens, position)  # "not" is further than NEGATION_WINDOW tokens away
    assert is_negated("i am not anxious".split(), 3)
    assert NEGATION_WINDOW == 3


def test_modal_negation_is_not_polarity_negation():
    # "I can't stop worrying" still expresses worry; only the broader guardrail set treats it as negation.
    assert "cant" not in POLARITY_NEGATORS
    assert "not" in POLARITY_NEGATORS
