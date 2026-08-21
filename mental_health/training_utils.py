"""Shared reproducibility and optional experiment-tracking helpers."""

from __future__ import annotations

import json
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd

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


def load_dataset() -> pd.DataFrame:
    frame = pd.read_csv(ROOT / "data.csv", usecols=["statement", "status"])
    frame = frame.dropna(subset=["statement", "status"]).copy()
    frame["statement"] = frame["statement"].astype(str)
    if frame.empty:
        raise ValueError("Dataset contains no usable rows.")
    return frame


def mlflow_run(name: str):
    """Return an MLflow run when the optional package is installed, otherwise a no-op."""
    try:
        import mlflow
    except ImportError:
        return nullcontext(None)
    mlflow.set_tracking_uri(str(ROOT / "mlruns"))
    mlflow.set_experiment("mental-health-text-classification")
    return mlflow.start_run(run_name=name)
