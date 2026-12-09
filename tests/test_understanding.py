import pytest

from mental_health.understanding import analyze_text, model_uncertainty, normalize_hinglish


def test_hinglish_normalization_is_conservative_and_auditable():
    normalized, replacements = normalize_hinglish("Mujhe bahut tension hai aur neend nahi")
    assert "stress" in normalized
    assert "sleep" in normalized
    assert {item["source"] for item in replacements} >= {"mujhe", "bahut", "tension", "neend", "nahi"}


def test_understanding_extracts_multiple_themes_and_support_intent():
    result = analyze_text("Please help me, I feel anxious and cannot sleep")
    assert result["intent"] == "seeking_support"
    assert {item["theme"] for item in result["themes"]} >= {"anxiety", "sleep"}
    assert result["input_quality"]["interpretable"] is True


def test_short_input_requests_clarification():
    result = analyze_text("sad")
    assert result["clarification"]["required_before_prediction"] is True


def test_uncertainty_abstains_for_out_of_domain_input():
    understanding = analyze_text("Give me a pasta recipe for dinner")
    model_result = {
        "label": "Normal",
        "confidence": 0.7,
        "top_predictions": [{"label": "Normal", "score": 0.7}, {"label": "Stress", "score": 0.1}],
    }
    uncertainty = model_uncertainty(model_result, understanding)
    assert uncertainty["abstained"] is True
    assert "outside_mental_health_text_domain" in uncertainty["reasons"]


def _result(label, scores, constituents=None):
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    result = {
        "label": label,
        "confidence": ranked[0][1],
        "top_predictions": [{"label": name, "score": score} for name, score in ranked[:3]],
    }
    if constituents:
        result["decision_policy"] = {"constituent_predictions": [{"label": name} for name in constituents]}
    return result


def test_ordinary_text_without_mental_health_vocabulary_is_classified_not_rejected():
    understanding = analyze_text("I'm going to the market to buy some vegetables for dinner tonight")
    assert understanding["input_quality"]["out_of_domain"] is False
    assert understanding["clarification"]["required_before_prediction"] is False


def test_weather_in_a_statement_is_not_an_off_task_request():
    assert analyze_text("Had a great day at the park, the weather was lovely")["input_quality"]["out_of_domain"] is False


@pytest.mark.parametrize(
    "statement",
    ["What is the weather forecast tomorrow?", "Can you write an email to my landlord", "Translate this into French please"],
)
def test_requests_for_other_tasks_are_off_task(statement):
    assert analyze_text(statement)["input_quality"]["out_of_domain"] is True


def test_short_statement_naming_a_feeling_is_accepted_but_one_word_is_not():
    assert analyze_text("I'm sad")["clarification"]["required_before_prediction"] is False
    assert analyze_text("sad")["clarification"]["required_before_prediction"] is True


@pytest.mark.parametrize(
    ("statement", "code"),
    [
        ("Estoy muy triste y no puedo dormir desde hace semanas.", "es"),
        ("Je me sens très anxieux et je n'arrive pas à dormir.", "fr"),
        ("Ich bin sehr traurig und kann nicht schlafen", "de"),
    ],
)
def test_latin_script_foreign_languages_are_not_sent_to_the_english_models(statement, code):
    result = analyze_text(statement)
    assert result["language"]["code"] == code
    assert result["language"]["supported"] is False
    assert result["clarification"]["required_before_prediction"] is True


@pytest.mark.parametrize(
    "statement",
    ["I can't stop worrying about the exam and my chest feels tight", "I have a lot of tension at work", "Today was a good day"],
)
def test_english_is_never_mistaken_for_a_foreign_language(statement):
    assert analyze_text(statement)["language"]["code"] == "en"


def test_link_without_personal_content_asks_for_clarification():
    result = analyze_text("http://example.com buy now cheap pills!!!")
    assert result["clarification"]["required_before_prediction"] is True
    assert "link_without_personal_content" in result["input_quality"]["reasons"]


def test_negation_reports_affirmed_cues_separately():
    negation = analyze_text("I am not sad but I am worried")["negation"]
    assert negation["cues"] == ["sad"]
    assert "worry" in negation["affirmed_cues"]


def test_label_supported_only_by_a_negated_cue_is_withheld():
    understanding = analyze_text("I don't feel anxious anymore, therapy really helped")
    uncertainty = model_uncertainty(_result("Anxiety", {"Anxiety": 0.62, "Normal": 0.2}), understanding)
    assert uncertainty["abstained"] is True
    assert "negation_contradicts_prediction" in uncertainty["reasons"]


def test_negation_does_not_withhold_a_label_that_has_other_support():
    understanding = analyze_text("I am not sad but I am worried about everything")
    uncertainty = model_uncertainty(_result("Anxiety", {"Anxiety": 0.72, "Normal": 0.1}), understanding)
    assert "negation_contradicts_prediction" not in uncertainty["reasons"]
    assert uncertainty["abstained"] is False


@pytest.mark.parametrize(
    ("top", "band", "abstained"),
    [(0.9, "high", False), (0.65, "high", False), (0.55, "medium", False), (0.45, "medium", False), (0.44, "low", True)],
)
def test_confidence_band_follows_the_calibrated_score(top, band, abstained):
    understanding = analyze_text("I feel anxious in crowded places and my mind keeps racing")
    uncertainty = model_uncertainty(_result("Anxiety", {"Anxiety": top, "Stress": 0.1}), understanding)
    assert uncertainty["confidence_band"] == band
    assert uncertainty["abstained"] is abstained


def test_model_disagreement_steps_the_band_down_once():
    understanding = analyze_text("I feel anxious in crowded places and my mind keeps racing")
    agreed = model_uncertainty(
        _result("Anxiety", {"Anxiety": 0.8, "Stress": 0.1}, ["Anxiety", "Anxiety", "Anxiety"]), understanding
    )
    split = model_uncertainty(
        _result("Anxiety", {"Anxiety": 0.8, "Stress": 0.1}, ["Anxiety", "Stress", "Depression"]), understanding
    )
    assert agreed["confidence_band"] == "high"
    assert split["confidence_band"] == "medium"
    assert "model_disagreement" in split["reasons"]
