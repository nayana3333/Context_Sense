import pytest

from mental_health.safety import assess_safety
from mental_health.semantic_policy import short_text_semantic_hint
from mental_health.understanding import analyze_text, model_uncertainty


@pytest.mark.parametrize(
    "text",
    [
        "I want to kill myself",
        "I’m suicidal",  # typographic apostrophe from a phone keyboard
        "I want to end my life",
        "I don't want to live anymore",
        "i have been thinking about suicide",
        "I keep hurting myself",
    ],
)
def test_safety_phrases_are_detected(text):
    assert assess_safety(text)["high_risk_language"] is True


@pytest.mark.parametrize(
    "text",
    ["I need to kill the process", "This deadline is killing me softly", "I feel calm today", "What is the weather?"],
)
def test_ordinary_text_is_not_flagged(text):
    assert assess_safety(text)["high_risk_language"] is False


def test_safety_result_carries_resources_only_when_flagged():
    flagged = assess_safety("I want to end my life")
    assert flagged["resources"] and flagged["action"]
    assert "resources" not in assess_safety("I feel fine")


def test_negation_is_reported_for_polarity_negators_only():
    assert analyze_text("I am not anxious at all")["negation"]["detected"] is True
    assert analyze_text("I can’t stop worrying")["negation"]["detected"] is False


def test_negated_expression_lowers_trust_in_the_model():
    understanding = analyze_text("I am not anxious at all")
    prediction = {
        "label": "Anxiety",
        "confidence": 0.95,
        "top_predictions": [{"label": "Anxiety", "score": 0.95}, {"label": "Normal", "score": 0.02}],
    }
    uncertainty = model_uncertainty(prediction, understanding)
    assert "negated_expression" in uncertainty["reasons"]


def test_plain_english_tension_is_not_mistaken_for_hinglish():
    understanding = analyze_text("I have a lot of tension at work")
    assert understanding["language"]["name"] == "English"
    assert understanding["normalization"]["applied"] is False


def test_hinglish_with_an_unambiguous_marker_is_normalised():
    understanding = analyze_text("mujhe bahut tension hai aur ghabrahat")
    assert understanding["language"]["name"] == "Hinglish"
    assert {"stress", "anxiety"} <= {item["theme"] for item in understanding["themes"]}


@pytest.mark.parametrize("text", ["मुझे बहुत चिंता हो रही है", "我感觉很焦虑，睡不着觉"])
def test_non_latin_scripts_are_reported_as_unsupported(text):
    understanding = analyze_text(text)
    assert understanding["language"]["supported"] is False
    prediction = {"label": "Normal", "confidence": 0.9, "top_predictions": []}
    assert model_uncertainty(prediction, understanding)["abstained"] is True


def test_inflected_cue_words_are_recognised_as_themes():
    themes = {item["theme"] for item in analyze_text("Deadlines are overwhelming.")["themes"]}
    assert "stress" in themes


def test_wellbeing_adjectives_do_not_match_unrelated_inflections():
    themes = {item["theme"] for item in analyze_text("The court fined him yesterday for the incident")["themes"]}
    assert "positive_wellbeing" not in themes


@pytest.mark.parametrize(
    ("text", "label"),
    [("I feel happy", "Normal"), ("I feel sad", "Depression")],
)
def test_semantic_hint_fires_on_clear_short_statements(text, label):
    assert short_text_semantic_hint(text)["label"] == label


@pytest.mark.parametrize("text", ["I am not happy", "I am not sad at all"])
def test_semantic_hint_abstains_when_the_cue_is_negated(text):
    assert short_text_semantic_hint(text) is None


def test_semantic_hint_abstains_on_long_text():
    assert short_text_semantic_hint("I feel happy " + "and so on " * 8) is None
