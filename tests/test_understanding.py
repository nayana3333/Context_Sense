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
