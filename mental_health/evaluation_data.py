"""Read committed evaluation evidence for the Evaluation Lab API."""

from __future__ import annotations

import csv
import json
import math
from functools import lru_cache
from pathlib import Path

from .registry import LABELS


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _wilson_interval(successes: int, total: int, z: float = 1.96) -> list[float]:
    """Return a 95% Wilson score interval for a binomial proportion."""
    proportion = successes / total
    denominator = 1 + (z**2 / total)
    centre = proportion + (z**2 / (2 * total))
    spread = z * math.sqrt((proportion * (1 - proportion) / total) + (z**2 / (4 * total**2)))
    return [round((centre - spread) / denominator, 4), round((centre + spread) / denominator, 4)]


def _load_calibration(reports: Path) -> dict | None:
    """Surface calibrate.py's output if it has been run; omit gracefully otherwise."""
    models = {}
    for model_name in ("svm", "lstm", "bert"):
        path = reports / f"calibration_{model_name}.json"
        if path.exists():
            models[model_name.upper()] = json.loads(path.read_text(encoding="utf-8"))
    if not models:
        return None
    return {
        "models": models,
        "method": "One temperature per model, grid-searched to minimize expected calibration error (ECE) on half of "
        "the validation rows and reported on the other, untouched half. Argmax -- and therefore accuracy and "
        "macro-F1 -- is unaffected by this transform.",
    }


def _load_agreement(reports: Path) -> dict:
    """Agreement on rows held out by every model, computed offline by evaluate.py."""
    path = reports / "agreement.json"
    if not path.exists():
        return {"available": False, "reason": "Run `python evaluate.py` to generate agreement.json."}
    agreement = json.loads(path.read_text(encoding="utf-8"))
    if agreement.get("available"):
        agreement["interpretation"] = (
            "Share of rows on which the models predict the identical label, measured only on rows that are in "
            "every model's validation set."
        )
    return agreement


@lru_cache(maxsize=4)
def load_evaluation_data(base_dir: str) -> dict:
    root = Path(base_dir)
    reports = root / "reports"
    summary = json.loads((reports / "evaluation_summary.json").read_text(encoding="utf-8"))

    details = {}
    predictions = {}
    for model_name in ("svm", "lstm", "bert"):
        model_key = model_name.upper()
        report_rows = _read_csv(reports / f"classification_report_{model_name}.csv")
        per_class = []
        for row in report_rows:
            label = row.get("")
            if label not in LABELS:
                continue
            per_class.append(
                {
                    "label": label,
                    "precision": round(float(row["precision"]), 4),
                    "recall": round(float(row["recall"]), 4),
                    "f1": round(float(row["f1-score"]), 4),
                    "support": int(float(row["support"])),
                }
            )

        matrix_rows = _read_csv(reports / f"confusion_matrix_{model_name}.csv")
        matrix = []
        for row in matrix_rows:
            actual = row.get("")
            matrix.append({"actual": actual, "counts": [int(row[label]) for label in LABELS]})

        prediction_rows = _read_csv(root / "preds" / f"val_predictions_{model_name}.csv")
        predictions[model_key] = [int(row["predicted_label"]) for row in prediction_rows]
        details[model_key] = {"per_class": per_class, "confusion_matrix": matrix}

    # Each model's sample count is its own: the shipped BERT weights were validated on a different
    # (unstratified, all-rows) split than SVM and LSTM. Per-model metrics are valid on each model's own
    # split; cross-model comparison uses only the rows all three held out (see _load_agreement).
    sample_counts = {model_key: len(values) for model_key, values in predictions.items()}
    splits = {entry["model"]: entry.get("split", {}) for entry in summary["models"]}

    model_statistics = {}
    for model_key, model_detail in details.items():
        sample_count = sample_counts[model_key]
        matrix = model_detail["confusion_matrix"]
        correct = sum(row["counts"][index] for index, row in enumerate(matrix))
        errors = sample_count - correct
        per_class = model_detail["per_class"]
        widest_gap = max(per_class, key=lambda row: abs(row["precision"] - row["recall"]))
        error_pairs = []
        for row_index, row in enumerate(matrix):
            for column_index, count in enumerate(row["counts"]):
                if row_index != column_index and count:
                    error_pairs.append(
                        {"actual": row["actual"], "predicted": LABELS[column_index], "count": count}
                    )
        model_statistics[model_key] = {
            "split": splits.get(model_key, {}).get("description"),
            "samples": sample_count,
            "correct": correct,
            "errors": errors,
            "error_rate": round(errors / sample_count, 4),
            "accuracy_ci_95": _wilson_interval(correct, sample_count),
            "macro_precision": round(sum(row["precision"] for row in per_class) / len(per_class), 4),
            "macro_recall": round(sum(row["recall"] for row in per_class) / len(per_class), 4),
            "widest_precision_recall_gap": {
                "label": widest_gap["label"],
                "precision": widest_gap["precision"],
                "recall": widest_gap["recall"],
                "gap": round(abs(widest_gap["precision"] - widest_gap["recall"]), 4),
            },
            "top_error_pairs": sorted(error_pairs, key=lambda item: item["count"], reverse=True)[:3],
        }

    agreement = _load_agreement(reports)

    class_distribution = [
        {
            "label": row["label"],
            "count": row["support"],
            "share": round(row["support"] / sample_counts["SVM"], 4),
        }
        for row in details["SVM"]["per_class"]
    ]
    largest_class = max(class_distribution, key=lambda row: row["count"])
    smallest_class = min(class_distribution, key=lambda row: row["count"])

    return {
        **summary,
        "details": details,
        "agreement": agreement,
        "audit": {
            "method": "Accuracy intervals use the 95% Wilson score method on each model's own validation split. "
            "Class distribution is the stratified split used by SVM and LSTM, which mirrors the full dataset.",
            "model_statistics": model_statistics,
            "class_distribution": class_distribution,
            "imbalance": {
                "largest_class": largest_class,
                "smallest_class": smallest_class,
                "largest_to_smallest_ratio": round(largest_class["count"] / smallest_class["count"], 2),
            },
            "recommendations": [
                {"use_case": "Highest validated quality", "model": "BERT", "basis": "Best accuracy and macro-F1."},
                {"use_case": "Fast interpretable baseline", "model": "SVM", "basis": "TF-IDF feature contributions and lightweight inference."},
                {"use_case": "Architecture comparison", "model": "LSTM", "basis": "Neural sequence baseline; not the quality-first default."},
            ],
            "limitations": [
                "Results come from one fixed 70/30 split and do not prove performance on new populations.",
                "BERT was validated on an older, unstratified split; cross-model figures use only rows in all three validation sets.",
                "The shipped BERT weights come from an earlier training run whose log reported 0.8360 accuracy; "
                "re-scoring those exact weights gives 0.8228, which is the figure reported here. Retrain with "
                "bert.py (shared split, recorded row ids) to make the BERT split fully verifiable.",
                "No demographic attributes are available, so demographic fairness cannot be measured responsibly.",
                "Model scores are not calibrated probabilities and the labels are not clinical diagnoses.",
            ],
        },
        "provenance": {
            "generated_by": "evaluate.py",
            "reports_directory": "reports/",
            "prediction_directory": "preds/",
            "latency_note": "Latency is runtime-dependent and is intentionally reported in Monitoring, not this saved benchmark.",
        },
        "calibration": _load_calibration(reports),
    }
