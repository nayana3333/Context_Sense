"""Generate reproducible benchmark summaries from saved validation predictions.

Every model's prediction file is checked against a *reproduced* validation split: the labels of
the rows that split selects must equal the file's ``true_label`` column, row for row. That makes
the saved predictions auditable instead of trusted, and it lets models that were validated on
different (but individually valid) splits be compared fairly on the rows all of them held out.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

from mental_health.training_utils import (
    encode_labels,
    load_config,
    load_dataset,
    load_raw,
    split_corrected,
    split_legacy_unstratified,
)

ROOT = Path(__file__).resolve().parent
LABEL_NAMES = ["Anxiety", "Bipolar", "Depression", "Normal", "Personality disorder", "Stress", "Suicidal"]
MODELS = ("svm", "lstm", "bert")

SPLIT_DESCRIPTIONS = {
    "stratified_cleaned": "70/30, seed 42, stratified, rows without statement text dropped",
    "legacy_unstratified": "70/30, seed 42, not stratified, all rows (original BERT training run)",
}


def reproduce_validation_rows(frame: pd.DataFrame, true_labels: np.ndarray, splits: dict[str, np.ndarray], raw):
    """Return ``(split_kind, row_ids)`` for the split whose labels equal ``true_labels``, else ``(None, None)``."""
    if "row_id" in frame.columns:
        ids = frame["row_id"].to_numpy()
        # Recorded ids are only trustworthy if they point at rows whose labels are the recorded true labels.
        if not np.array_equal(encode_labels(raw.loc[ids, "status"], LABEL_NAMES), true_labels):
            raise ValueError("row_id values do not point at rows with the recorded true labels.")
        for kind, known in splits.items():
            if np.array_equal(known, ids):
                return kind, ids
        return "recorded_row_ids", ids
    for kind, ids in splits.items():
        if len(ids) == len(true_labels) and np.array_equal(encode_labels(raw.loc[ids, "status"], LABEL_NAMES), true_labels):
            return kind, ids
    return None, None


def evaluate_model(model_name: str, report_dir: Path, splits: dict[str, np.ndarray], raw: pd.DataFrame) -> tuple[dict, dict]:
    prediction_path = ROOT / "preds" / f"val_predictions_{model_name}.csv"
    frame = pd.read_csv(prediction_path)
    required = {"true_label", "predicted_label"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{prediction_path} must contain {sorted(required)}")
    y_true = frame["true_label"].astype(int)
    y_pred = frame["predicted_label"].astype(int)
    labels = list(range(len(LABEL_NAMES)))

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(matrix, index=LABEL_NAMES, columns=LABEL_NAMES).to_csv(
        report_dir / f"confusion_matrix_{model_name}.csv"
    )
    pd.DataFrame(report).transpose().to_csv(report_dir / f"classification_report_{model_name}.csv")

    kind, row_ids = reproduce_validation_rows(frame, y_true.to_numpy(), splits, raw)
    summary = {
        "model": model_name.upper(),
        "samples": int(len(frame)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "micro_f1": round(float(f1_score(y_true, y_pred, average="micro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "cohen_kappa": round(float(cohen_kappa_score(y_true, y_pred)), 4),
        "prediction_file": prediction_path.relative_to(ROOT).as_posix(),
        "split": {
            "kind": kind,
            "description": SPLIT_DESCRIPTIONS.get(kind, "recorded row ids" if kind else "could not be reproduced"),
            "verified_against_dataset": kind is not None,
            "validation_fraction": 0.3,
            "random_seed": 42,
        },
    }
    aligned = None
    if row_ids is not None:
        aligned = pd.DataFrame({"true": y_true.to_numpy(), "pred": y_pred.to_numpy()}, index=pd.Index(row_ids, name="row_id"))
    return summary, aligned


def compute_agreement(aligned: dict[str, pd.DataFrame | None]) -> dict:
    """Agreement and head-to-head accuracy on rows held out by *every* model."""
    if any(frame is None for frame in aligned.values()):
        missing = [name.upper() for name, frame in aligned.items() if frame is None]
        return {
            "available": False,
            "reason": f"Validation rows for {', '.join(missing)} could not be reproduced from the dataset.",
        }
    shared = aligned[MODELS[0]].index
    for frame in aligned.values():
        shared = shared.intersection(frame.index)
    if len(shared) == 0:
        return {"available": False, "reason": "The models share no held-out rows."}
    rows = {name: frame.loc[shared] for name, frame in aligned.items()}
    truth = rows["svm"]["true"].to_numpy()
    for name, frame in rows.items():
        if not np.array_equal(frame["true"].to_numpy(), truth):
            raise ValueError(f"{name}: labels disagree with the other models on shared rows; splits are corrupt.")
    preds = {name: frame["pred"].to_numpy() for name, frame in rows.items()}
    n = len(shared)

    def share(*names: str) -> float:
        first = preds[names[0]]
        return round(float(np.mean(np.all([preds[name] == first for name in names[1:]], axis=0))), 4)

    return {
        "available": True,
        "samples": int(n),
        "all_three": share("svm", "lstm", "bert"),
        "svm_lstm": share("svm", "lstm"),
        "svm_bert": share("svm", "bert"),
        "lstm_bert": share("lstm", "bert"),
        "head_to_head": {
            name.upper(): {
                "accuracy": round(float(accuracy_score(truth, preds[name])), 4),
                "macro_f1": round(float(f1_score(truth, preds[name], average="macro")), 4),
            }
            for name in MODELS
        },
        "basis": "SVM and LSTM splits are reproduced exactly; the shipped BERT weights were trained in an earlier "
        "run whose split is reconstructed from its seed and cannot be independently verified.",
    }


def main() -> None:
    config = load_config()
    raw = load_raw()
    usable = load_dataset()
    _train_ids, corrected_validation = split_corrected(usable, config)
    splits = {
        "stratified_cleaned": corrected_validation,
        "legacy_unstratified": split_legacy_unstratified(raw, config),
    }

    report_dir = ROOT / "reports"
    report_dir.mkdir(exist_ok=True)
    summaries, aligned = [], {}
    for name in MODELS:
        summary, rows = evaluate_model(name, report_dir, splits, raw)
        summaries.append(summary)
        aligned[name] = rows
    agreement = compute_agreement(aligned)

    output = {
        "dataset_rows": int(len(raw)),
        "usable_rows": int(len(usable)),
        "labels": LABEL_NAMES,
        "models": summaries,
    }
    (report_dir / "evaluation_summary.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    (report_dir / "agreement.json").write_text(json.dumps(agreement, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(summaries).drop(columns=["split"]).to_string(index=False))
    for summary in summaries:
        print(f"{summary['model']}: split = {summary['split']['description']} (verified={summary['split']['verified_against_dataset']})")
    if agreement["available"]:
        print(f"\nAgreement on {agreement['samples']} rows held out by all three models: {agreement['all_three']:.1%} unanimous")
        for name, stats in agreement["head_to_head"].items():
            print(f"  {name}: accuracy {stats['accuracy']:.4f}, macro-F1 {stats['macro_f1']:.4f}")
    else:
        print(f"\nAgreement unavailable: {agreement['reason']}")
    print(f"\nReports written to {report_dir}")


if __name__ == "__main__":
    main()
