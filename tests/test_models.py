import re

import pytest


@pytest.mark.slow
@pytest.mark.parametrize("model_name,expected_name", [("lstm", "LSTM"), ("bert", "BERT")])
def test_real_neural_model_smoke(app, model_name, expected_name):
    registry = app.extensions["model_registry"]
    result = registry.predict(model_name, "I feel anxious and cannot sleep.")
    assert result["model"] == expected_name
    assert re.fullmatch(rf"{model_name}-v\d+", result["model_version"])
    assert 0 <= result["confidence"] <= 1
    assert len(result["top_predictions"]) == 3
    assert result["explanation"]["method"] == "gradient x input saliency (token-level)"
    assert 1 <= len(result["explanation"]["top_terms"]) <= 5
    assert all(isinstance(item["contribution"], float) for item in result["explanation"]["top_terms"])


def test_all_model_bundles_are_complete(app):
    statuses = app.extensions["model_registry"].statuses()
    assert all(model["artifacts_complete"] for model in statuses)


@pytest.mark.slow
@pytest.mark.parametrize(
    "statement,expected_label",
    [("I am very very sad", "Depression"), ("I am very very happy", "Normal")],
)
def test_recommended_policy_handles_obvious_short_text(app, statement, expected_label):
    result = app.extensions["model_registry"].predict("contextsense", statement)
    assert result["label"] == expected_label
    assert result["decision_policy"]["name"] == "short_text_semantic_guardrail"
