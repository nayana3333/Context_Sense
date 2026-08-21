"""Generate reproducible benchmark summaries from saved validation predictions."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

ROOT = Path(__file__).resolve().parent
LABEL_NAMES = ["Anxiety", "Bipolar", "Depression", "Normal", "Personality disorder", "Stress", "Suicidal"]


def evaluate_model(model_name: str, report_dir: Path) -> dict:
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
    return {
        "model": model_name.upper(),
        "samples": int(len(frame)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "micro_f1": round(float(f1_score(y_true, y_pred, average="micro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "cohen_kappa": round(float(cohen_kappa_score(y_true, y_pred)), 4),
        "prediction_file": str(prediction_path.relative_to(ROOT)),
        "split": {"validation_fraction": 0.3, "random_seed": 42},
    }


def main() -> None:
    report_dir = ROOT / "reports"
    report_dir.mkdir(exist_ok=True)
    summaries = [evaluate_model(name, report_dir) for name in ("svm", "lstm", "bert")]
    output = {"dataset_rows": 53_043, "labels": LABEL_NAMES, "models": summaries}
    (report_dir / "evaluation_summary.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"\nReports written to {report_dir}")


if __name__ == "__main__":
    main()
