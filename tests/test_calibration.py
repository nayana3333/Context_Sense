import json

import numpy as np

from calibrate import _best_temperature, _expected_calibration_error, _softmax
from mental_health.registry import _confidence_type, _load_temperature


def test_softmax_temperature_does_not_change_argmax():
    scores = np.array([[3.0, 1.0, 0.5]])
    baseline = _softmax(scores, 1.0).argmax(axis=1)
    for temperature in (0.1, 0.5, 2.0, 5.0):
        assert _softmax(scores, temperature).argmax(axis=1)[0] == baseline[0]


def test_higher_temperature_flattens_confidence():
    scores = np.array([[5.0, 0.0, 0.0]])
    sharp = _softmax(scores, 0.5).max()
    flat = _softmax(scores, 5.0).max()
    assert flat < sharp


def test_ece_is_zero_when_perfectly_calibrated():
    # Confidence exactly matches empirical accuracy in each bucket.
    confidences = np.array([0.9] * 90 + [0.9] * 10)
    correct = np.array([True] * 90 + [False] * 10)
    ece, bins = _expected_calibration_error(confidences, correct)
    assert ece == 0.0
    populated = [b for b in bins if b["count"]]
    assert len(populated) == 1
    assert populated[0]["avg_confidence"] == populated[0]["accuracy"]


def test_ece_is_positive_when_overconfident():
    confidences = np.array([0.99] * 100)
    correct = np.array([True] * 60 + [False] * 40)
    ece, _ = _expected_calibration_error(confidences, correct)
    assert ece > 0.3


def test_best_temperature_flattens_a_genuinely_overconfident_model():
    rng = np.random.default_rng(0)
    n = 2000
    predicted_label = rng.integers(0, 3, size=n)
    # Near-100% confidence in the predicted label, but only 70% of predictions are actually
    # correct -- a textbook overconfident model. Fitting should push temperature above 1 to
    # flatten the softmax toward the true ~70% accuracy.
    scores = np.full((n, 3), -5.0)
    scores[np.arange(n), predicted_label] = 5.0
    correct = rng.random(n) < 0.70
    ece_before, _ = _expected_calibration_error(_softmax(scores, 1.0).max(axis=1), correct)
    temperature = _best_temperature(scores, correct)
    ece_after, _ = _expected_calibration_error(_softmax(scores, temperature).max(axis=1), correct)
    assert temperature > 1.0
    assert ece_after < ece_before


def test_load_temperature_defaults_to_one_when_missing(tmp_path):
    assert _load_temperature(str(tmp_path), "svm") == 1.0


def test_load_temperature_reads_report(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "calibration_svm.json").write_text(json.dumps({"temperature": 0.5}), encoding="utf-8")
    assert _load_temperature(str(tmp_path), "svm") == 0.5


def test_confidence_type_uncalibrated():
    assert _confidence_type("model softmax score", 1.0) == "model softmax score (not calibrated probability)"


def test_confidence_type_calibrated():
    label = _confidence_type("model softmax score", 0.5)
    assert "temperature-scaled" in label
    assert "T=0.5" in label
    assert "not a clinical probability" in label
