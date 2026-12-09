import json

import numpy as np
import pandas as pd
import pytest

import calibrate
import evaluate
from mental_health.training_utils import split_corrected, split_legacy_unstratified

LABELS = evaluate.LABEL_NAMES


@pytest.fixture(scope="module")
def raw():
    return evaluate.load_raw()


def test_reproduced_splits_match_the_committed_prediction_files(raw):
    """The committed predictions must describe the rows the code says they do; otherwise every metric is unanchored."""
    config = evaluate.load_config()
    splits = {
        "stratified_cleaned": split_corrected(evaluate.load_dataset(), config)[1],
        "legacy_unstratified": split_legacy_unstratified(raw, config),
    }
    expected = {"svm": "stratified_cleaned", "lstm": "stratified_cleaned", "bert": "legacy_unstratified"}
    for model, kind in expected.items():
        frame = pd.read_csv(evaluate.ROOT / "preds" / f"val_predictions_{model}.csv")
        found, ids = evaluate.reproduce_validation_rows(frame, frame["true_label"].to_numpy(), splits, raw)
        assert found == kind, model
        assert len(ids) == len(frame)


def test_recorded_row_ids_must_point_at_the_recorded_labels(raw):
    ids = np.array([0, 1, 2, 3])
    true = evaluate.encode_labels(raw.loc[ids, "status"], LABELS)
    frame = pd.DataFrame({"true_label": true, "predicted_label": true, "row_id": ids})
    kind, returned = evaluate.reproduce_validation_rows(frame, true, {}, raw)
    assert kind == "recorded_row_ids" and list(returned) == [0, 1, 2, 3]

    wrong = frame.assign(true_label=(true + 1) % len(LABELS))
    with pytest.raises(ValueError, match="row_id"):
        evaluate.reproduce_validation_rows(wrong, wrong["true_label"].to_numpy(), {}, raw)


def test_agreement_is_computed_on_the_shared_rows_only():
    index = pd.Index([1, 2, 3, 4], name="row_id")
    truth = [0, 1, 2, 3]
    aligned = {
        "svm": pd.DataFrame({"true": truth, "pred": [0, 1, 2, 0]}, index=index),
        "lstm": pd.DataFrame({"true": truth, "pred": [0, 1, 0, 0]}, index=index),
        "bert": pd.DataFrame({"true": truth[1:], "pred": [1, 2, 3]}, index=index[1:]),  # row 1 not held out for BERT
    }
    result = evaluate.compute_agreement(aligned)
    assert result["available"] is True and result["samples"] == 3
    assert result["head_to_head"]["BERT"]["accuracy"] == 1.0


def test_agreement_is_unavailable_without_every_model():
    assert evaluate.compute_agreement({"svm": None, "lstm": None, "bert": None})["available"] is False


def test_committed_reports_are_internally_consistent():
    summary = json.loads((evaluate.ROOT / "reports" / "evaluation_summary.json").read_text(encoding="utf-8"))
    for model in summary["models"].values() if isinstance(summary["models"], dict) else summary["models"]:
        frame = pd.read_csv(evaluate.ROOT / model["prediction_file"])
        assert model["samples"] == len(frame)
        assert model["accuracy"] == pytest.approx((frame["true_label"] == frame["predicted_label"]).mean(), abs=1e-4)
        assert model["split"]["verified_against_dataset"] is True


# ---- calibration ---------------------------------------------------------------------------------

def _overconfident_scores(rows=4000, classes=7, seed=0):
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, classes, rows)
    scores = rng.normal(0, 1, (rows, classes))
    right = rng.random(rows) < 0.6  # model is right 60% of the time...
    predicted = np.where(right, truth, (truth + 1 + rng.integers(0, classes - 1, rows)) % classes)
    scores[np.arange(rows), predicted] += 12  # ...but always very sure
    return scores, truth, scores.argmax(axis=1)


def test_calibration_improves_held_out_ece_without_changing_predictions():
    scores, truth, predicted = _overconfident_scores()
    result = calibrate.calibrate_model("svm", scores, truth, predicted)
    assert result["ece_after"] < result["ece_before"]
    assert result["temperature"] > 1  # overconfidence is fixed by flattening
    assert result["samples_fit"] + result["samples_reported"] == result["samples"]
    assert np.array_equal((scores / result["temperature"]).argmax(axis=1), predicted)


def test_calibration_refuses_scores_that_do_not_reproduce_the_saved_predictions():
    scores, truth, predicted = _overconfident_scores()
    corrupted = predicted.copy()
    corrupted[: len(corrupted) // 10] = (corrupted[: len(corrupted) // 10] + 1) % 7
    with pytest.raises(ValueError, match="reproduce only"):
        calibrate.calibrate_model("bert", scores, truth, corrupted)


def test_cached_scores_are_invalidated_when_the_model_files_change(tmp_path, monkeypatch):
    monkeypatch.setattr(calibrate, "CACHE_DIR", tmp_path)
    fingerprints = iter(["weights-v1", "weights-v1", "weights-v2"])
    monkeypatch.setattr(calibrate, "_fingerprint", lambda name: next(fingerprints))
    calls = []

    def scorer(texts):
        calls.append(len(texts))
        return np.zeros((len(texts), 7)) + len(calls)

    monkeypatch.setitem(calibrate.SCORERS, "svm", scorer)
    first = calibrate._cached_scores("svm", ["a", "b"], rescore=False)
    cached = calibrate._cached_scores("svm", ["a", "b"], rescore=False)
    refreshed = calibrate._cached_scores("svm", ["a", "b"], rescore=False)
    assert len(calls) == 2 and np.array_equal(first, cached) and not np.array_equal(first, refreshed)
