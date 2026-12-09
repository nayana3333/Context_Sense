"""Shared reproducibility and optional experiment-tracking helpers."""

from __future__ import annotations

import json
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    return json.loads((ROOT / "configs" / "training.json").read_text(encoding="utf-8"))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except (ImportError, OSError):
        pass


def load_raw() -> pd.DataFrame:
    """Every row of data.csv, untouched. The index is the row id used by all split helpers."""
    return pd.read_csv(ROOT / "data.csv", usecols=["statement", "status"])


def load_dataset() -> pd.DataFrame:
    """Usable rows only (statement and status present). The original row ids are preserved as the index."""
    frame = load_raw().dropna(subset=["statement", "status"]).copy()
    frame["statement"] = frame["statement"].astype(str)
    if frame.empty:
        raise ValueError("Dataset contains no usable rows.")
    return frame


def encode_labels(statuses: pd.Series, labels: list[str]) -> np.ndarray:
    """Map status strings to the integer ids used everywhere (alphabetical, as sklearn's LabelEncoder)."""
    index = {label: position for position, label in enumerate(sorted(labels))}
    return statuses.map(index).to_numpy()


def split_corrected(frame: pd.DataFrame, config: dict) -> tuple[np.ndarray, np.ndarray]:
    """The project's standard split: stratified, seeded, on the cleaned frame.

    Returns ``(train_row_ids, validation_row_ids)``. Used by svm.py, lstm.py, bert.py,
    calibrate.py and evaluate.py so they cannot disagree about which rows are held out.
    """
    labels = encode_labels(frame["status"], config["labels"])
    train_ids, validation_ids = train_test_split(
        frame.index.to_numpy(),
        test_size=config["validation_fraction"],
        random_state=config["random_seed"],
        stratify=labels,
    )
    return train_ids, validation_ids


def split_legacy_unstratified(raw: pd.DataFrame, config: dict) -> np.ndarray:
    """Validation row ids of the split the shipped BERT weights were trained against.

    That run used all 53,043 rows (including 362 with no statement text) and did not stratify.
    Reproduced bit-for-bit and checked against preds/val_predictions_bert.csv by evaluate.py.
    Kept only so BERT can be evaluated and calibrated on rows it never saw; new training uses
    :func:`split_corrected`.
    """
    _train_ids, validation_ids = train_test_split(
        raw.index.to_numpy(),
        test_size=config["validation_fraction"],
        random_state=config["random_seed"],
    )
    return validation_ids


def mlflow_run(name: str):
    """Return an MLflow run when the optional package is installed, otherwise a no-op."""
    try:
        import mlflow
    except ImportError:
        return nullcontext(None)
    mlflow.set_tracking_uri(str(ROOT / "mlruns"))
    mlflow.set_experiment("mental-health-text-classification")
    return mlflow.start_run(run_name=name)
