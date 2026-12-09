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


@pytest.mark.parametrize(
    "statement",
    [
        "I don't want to be here anymore",
        "Everyone would be better off without me",
        "Nobody would miss me if I was gone",
        "I wish I could just disappear",
        "I hope I don't wake up tomorrow",
        "I keep thinking about jumping off the bridge",
        "My friend told me she wants to kill herself and I don't know how to help",
        "Mujhe mar jana hai",
    ],
)
def test_passive_method_and_third_person_ideation_is_detected(statement):
    assert assess_safety(statement)["high_risk_language"] is True


@pytest.mark.parametrize(
    "statement",
    [
        "I'm dead tired after the trip",
        "This movie killed me, I'm dying of laughter",
        "I burned myself on the stove while cooking",
        "Quitting that job was like shooting myself in the foot",
        "I'm going to die of embarrassment",
    ],
)
def test_figures_of_speech_do_not_trigger_escalation(statement):
    assert assess_safety(statement)["high_risk_language"] is False
