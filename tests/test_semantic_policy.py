from mental_health.semantic_policy import short_text_semantic_hint


def test_obvious_short_depression_cue():
    assert short_text_semantic_hint("I am very very sad")["label"] == "Depression"


def test_obvious_short_positive_cue():
    assert short_text_semantic_hint("I am very very happy")["label"] == "Normal"


def test_policy_abstains_on_ambiguous_cues():
    assert short_text_semantic_hint("I am happy but also sad") is None


def test_policy_abstains_on_long_text():
    statement = "I feel sad " + "and I want to explain the full situation carefully " * 3
    assert short_text_semantic_hint(statement) is None
