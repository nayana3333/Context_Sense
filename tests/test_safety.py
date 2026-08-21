import pytest

from mental_health.safety import assess_safety


def test_high_risk_language_adds_support_without_a_model_label():
    result = assess_safety("I want to end my life")
    assert result["high_risk_language"] is True
    assert result["resources"]
    assert "label" not in result


def test_ordinary_text_does_not_trigger_crisis_escalation():
    result = assess_safety("Work was difficult today")
    assert result["high_risk_language"] is False
    assert "resources" not in result


def test_hinglish_high_risk_language_is_detected():
    result = assess_safety("Mujhe jeena nahi hai")
    assert result["high_risk_language"] is True


@pytest.mark.parametrize(
    "statement",
    [
        "I am sad so I will die by committing suicide",
        "I am thinking about suicide",
        "I'm suicidal",
        "I have started self-harming",
    ],
)
def test_additional_explicit_high_risk_phrases_are_detected(statement):
    assert assess_safety(statement)["high_risk_language"] is True


def test_general_discussion_of_prevention_does_not_trigger_escalation():
    assert assess_safety("This article discusses suicide prevention research")["high_risk_language"] is False
