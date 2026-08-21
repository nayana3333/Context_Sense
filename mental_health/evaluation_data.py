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
        "method": "Temperature scaling grid-searched to minimize expected calibration error (ECE) on a held-out "
        "validation split; argmax -- and therefore accuracy and macro-F1 -- is unaffected by this transform.",
    }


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

    # Each model's sample count is its own -- models retrained on a newer,
    # cleaner split (e.g. after fixing a bug) legitimately have a different
    # validation size than a model still on its original split. Cross-model
    # agreement below is only meaningful when the splits actually match.
    sample_counts = {model_key: len(values) for model_key, values in predictions.items()}
    aligned = len(set(sample_counts.values())) == 1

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

    if aligned:
        svm, lstm, bert = predictions["SVM"], predictions["LSTM"], predictions["BERT"]
        unanimous = sum(a == b == c for a, b, c in zip(svm, lstm, bert, strict=True))
        agreement = {
            "available": True,
            "samples": sample_counts["SVM"],
            "all_three": round(unanimous / sample_counts["SVM"], 4),
            "svm_lstm": round(sum(a == b for a, b in zip(svm, lstm, strict=True)) / sample_counts["SVM"], 4),
            "svm_bert": round(sum(a == b for a, b in zip(svm, bert, strict=True)) / sample_counts["SVM"], 4),
            "lstm_bert": round(sum(a == b for a, b in zip(lstm, bert, strict=True)) / sample_counts["SVM"], 4),
            "interpretation": "Agreement measures identical predicted labels on the same saved validation rows.",
        }
    else:
        agreement = {
            "available": False,
            "samples": sample_counts,
            "interpretation": "Not computable right now: models were validated on different-sized splits "
            "(e.g. one model was retrained on a corrected dataset while another is pending retraining). "
            "Each model's own accuracy and error analysis below is still independently valid.",
        }

    class_distribution = [
        {
            "label": row["label"],
            "count": row["support"],
            "share": round(row["support"] / sample_counts["BERT"], 4),
        }
        for row in details["BERT"]["per_class"]
    ]
    largest_class = max(class_distribution, key=lambda row: row["count"])
    smallest_class = min(class_distribution, key=lambda row: row["count"])

    return {
        **summary,
        "details": details,
        "agreement": agreement,
        "audit": {
            "method": "Accuracy intervals use the 95% Wilson score method on the shared validation split.",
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
