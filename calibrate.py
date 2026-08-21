"""Fit temperature scaling per model on the shared validation split.

Temperature scaling divides every raw score by one learned scalar T before
softmax. Argmax is unchanged -- dividing every class's score by the same
positive constant cannot change which score is largest -- so accuracy and
macro-F1 in evaluate.py stay exactly as reported. Only the *sharpness* of the
resulting probability distribution changes, which is what "calibration" means
here: after fitting, a statement the model calls "80% confident" should be
right about 80% of the time, measured via expected calibration error (ECE)
over validation-set reliability bins.

Reruns model inference over a freshly drawn 70/30 validation split (same
seed and fraction as everywhere else in this repo) to recover raw per-class
scores, which are not saved by svm.py/lstm.py/bert.py (only hard predicted
labels are). Note: this split does not reproduce the exact historical split
used to originally train the shipped artifacts row-for-row -- scikit-learn's
train_test_split shuffling is not guaranteed stable across library versions
for the same random_state, and training_utils.load_dataset() also drops ~362
NaN-statement rows that the original training run appears not to have
dropped (53,043 vs. 52,681 usable rows). Neither of those affects the shipped
models or their benchmarked accuracy/macro-F1 (evaluate.py reads back the
frozen prediction files and is unaffected); they only mean this script uses
its own fresh, internally-consistent split rather than the historical one,
verified below by an accuracy sanity check against the documented benchmark
rather than a row-for-row match.
"""

from __future__ import annotations

import json
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from mental_health.registry import LABELS, clean_text
from mental_health.training_utils import ROOT, load_config, load_dataset

N_BINS = 15
TEMPERATURE_GRID = np.arange(0.05, 5.01, 0.05)
# Fresh split's accuracy must land within this many points of the documented
# benchmark, or something is actually wrong with model loading/scoring.
BENCHMARK_ACCURACY = {"svm": 0.7699, "lstm": 0.7548, "bert": 0.8360}
ACCURACY_TOLERANCE = 0.04


def _softmax(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = scores / temperature
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _expected_calibration_error(confidences: np.ndarray, correct: np.ndarray) -> tuple[float, list[dict]]:
    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    total = len(confidences)
    ece = 0.0
    reliability = []
    for index, (low, high) in enumerate(zip(edges[:-1], edges[1:], strict=False)):
        mask = (confidences > low) & (confidences <= high) if index else (confidences >= low) & (confidences <= high)
        count = int(mask.sum())
        entry = {"bin_low": round(float(low), 3), "bin_high": round(float(high), 3), "count": count}
        if count:
            avg_confidence = float(confidences[mask].mean())
            accuracy = float(correct[mask].mean())
            ece += (count / total) * abs(avg_confidence - accuracy)
            entry.update({"avg_confidence": round(avg_confidence, 4), "accuracy": round(accuracy, 4)})
        else:
            entry.update({"avg_confidence": None, "accuracy": None})
        reliability.append(entry)
    return round(float(ece), 4), reliability


def _best_temperature(scores: np.ndarray, correct: np.ndarray) -> float:
    best_temp, best_ece = 1.0, float("inf")
    for temperature in TEMPERATURE_GRID:
        confidences = _softmax(scores, temperature).max(axis=1)
        ece, _ = _expected_calibration_error(confidences, correct)
        if ece < best_ece:
            best_ece, best_temp = ece, float(temperature)
    if best_temp in (float(TEMPERATURE_GRID[0]), float(TEMPERATURE_GRID[-1])):
        print(
            f"  WARNING: optimal temperature {best_temp} sits at the search grid boundary -- "
            "widen TEMPERATURE_GRID and rerun before trusting this value."
        )
    return round(best_temp, 2)


def _svm_scores(val_texts: pd.Series) -> np.ndarray:
    model_dir = ROOT / "results" / "SVM"
    model = joblib.load(model_dir / "svm_model.joblib")
    vectorizer = joblib.load(model_dir / "tfidf_vectorizer.joblib")
    vectors = vectorizer.transform(val_texts.map(clean_text))
    return np.asarray(model.decision_function(vectors))


def _lstm_scores(val_texts: pd.Series) -> np.ndarray:
    import torch
    import torch.nn as nn

    model_dir = ROOT / "results" / "LSTM"
    vocab = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))

    class LSTMClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(config["vocab_size"], config["embed_dim"], padding_idx=0)
            self.lstm = nn.LSTM(config["embed_dim"], config["hidden_dim"], batch_first=True)
            self.fc = nn.Linear(config["hidden_dim"], config["output_dim"])

        def forward(self, inputs, lengths):
            # Packing matters: without it, hidden[-1] on a padded batch reflects
            # trailing pad-zero steps too, which biases scores by batch
            # composition -- see lstm.py's LSTMClassifier docstring.
            embedded = self.embedding(inputs)
            packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, (hidden, _) = self.lstm(packed)
            return self.fc(hidden[-1])

    model = LSTMClassifier()
    model.load_state_dict(torch.load(model_dir / "lstm_model.pt", map_location="cpu", weights_only=True))
    model.eval()

    texts = val_texts.tolist()
    batches = []
    with torch.inference_mode():
        for start in range(0, len(texts), 128):
            batch = texts[start : start + 128]
            sequences = [
                torch.tensor([vocab.get(token, 1) for token in re.findall(r"\b\w+\b", text.lower())] or [1])
                for text in batch
            ]
            lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
            padded = nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=0)
            batches.append(model(padded, lengths).numpy())
            print(f"  LSTM scoring: {min(start + 128, len(texts))}/{len(texts)}", end="\r")
    print()
    return np.concatenate(batches, axis=0)


def _bert_scores(val_texts: pd.Series) -> np.ndarray:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = ROOT / "results" / "BERT"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    model.eval()

    texts = val_texts.tolist()
    batches = []
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            batch = texts[start : start + 32]
            encoded = tokenizer(batch, truncation=True, padding=True, max_length=128, return_tensors="pt")
            batches.append(model(**encoded).logits.numpy())
            print(f"  BERT scoring: {min(start + 32, len(texts))}/{len(texts)}", end="\r")
    print()
    return np.concatenate(batches, axis=0)


def calibrate_model(name: str, scores: np.ndarray, true_labels: np.ndarray) -> dict:
    predicted = scores.argmax(axis=1)
    correct = predicted == true_labels
    accuracy = float(correct.mean())
    expected = BENCHMARK_ACCURACY[name]
    if abs(accuracy - expected) > ACCURACY_TOLERANCE:
        raise ValueError(
            f"{name}: fresh-split accuracy {accuracy:.4f} is more than {ACCURACY_TOLERANCE} away from the "
            f"documented benchmark {expected} -- something is wrong with model loading or scoring, not just "
            "split drift."
        )

    ece_before, reliability_before = _expected_calibration_error(_softmax(scores, 1.0).max(axis=1), correct)
    temperature = _best_temperature(scores, correct)
    ece_after, reliability_after = _expected_calibration_error(_softmax(scores, temperature).max(axis=1), correct)

    return {
        "model": name.upper(),
        "temperature": temperature,
        "samples": int(len(true_labels)),
        "accuracy_on_this_split": round(accuracy, 4),
        "ece_before": ece_before,
        "ece_after": ece_after,
        "improvement": round(ece_before - ece_after, 4),
        "reliability_before": reliability_before,
        "reliability_after": reliability_after,
        "method": f"temperature scaling, grid-searched over T in [{TEMPERATURE_GRID[0]:.2f}, {TEMPERATURE_GRID[-1]:.2f}] "
        "to minimize expected calibration error on the shared validation split; argmax (and therefore "
        "accuracy/macro-F1) is unchanged",
    }


def main() -> None:
    config = load_config()
    seed = config["random_seed"]
    frame = load_dataset()
    encoder = LabelEncoder().fit(config["labels"])
    labels = encoder.transform(frame["status"])
    _, val_texts, _, val_labels = train_test_split(
        frame["statement"], labels, test_size=config["validation_fraction"], random_state=seed, stratify=labels
    )
    val_labels = np.asarray(val_labels)

    report_dir = ROOT / "reports"
    report_dir.mkdir(exist_ok=True)
    summaries = []
    scorers = {"svm": _svm_scores, "lstm": _lstm_scores, "bert": _bert_scores}
    for name, scorer in scorers.items():
        print(f"Scoring {name.upper()} on {len(val_texts)} validation statements...")
        scores = scorer(val_texts)
        result = calibrate_model(name, scores, val_labels)
        (report_dir / f"calibration_{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        summaries.append(result)
        print(
            f"  {name.upper()}: accuracy={result['accuracy_on_this_split']} (benchmark {BENCHMARK_ACCURACY[name]}), "
            f"T={result['temperature']}, ECE {result['ece_before']} -> {result['ece_after']}"
        )

    (report_dir / "calibration_summary.json").write_text(
        json.dumps({"labels": LABELS, "models": [{k: v for k, v in s.items() if "reliability" not in k} for s in summaries]}, indent=2),
        encoding="utf-8",
    )
    print(f"\nCalibration reports written to {report_dir}")


if __name__ == "__main__":
    main()
