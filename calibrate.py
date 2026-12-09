"""Fit temperature scaling per model and report calibration on held-out rows.

Temperature scaling divides every raw score by one learned scalar T before softmax. Argmax is
unchanged -- dividing every class's score by the same positive constant cannot change which score is
largest -- so accuracy and macro-F1 in evaluate.py stay exactly as reported. Only the *sharpness* of
the probability distribution changes, which is what "calibration" means here: after fitting, a
statement the model calls "80% confident" should be right about 80% of the time, measured by
expected calibration error (ECE) over reliability bins.

Method, and why it can be trusted
---------------------------------
* Each model is scored on **its own validation rows**: SVM and LSTM on the standard stratified split,
  BERT on the legacy unstratified split its weights were trained against. Both are reproduced from
  ``mental_health.training_utils`` and verified against the saved prediction files. Using one split for
  every model would let BERT score rows it trained on, which inflates accuracy and corrupts the fit.
* The scores' argmax must reproduce the model's saved predictions (>= 99.5% of rows). If not, the
  weights, preprocessing or split are not what the benchmark used, and the script stops.
* The validation rows are split in half (stratified, seeded). T is fit on one half and ECE before and
  after is **reported on the other, untouched half**, so the headline improvement is not in-sample.
* Raw scores are cached in ``training_output/`` keyed by a fingerprint of the model files, so a retrained
  model can never silently reuse stale scores. Pass ``--rescore`` to force a fresh pass.
"""

from __future__ import annotations

import argparse
import json
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from mental_health.registry import clean_text
from mental_health.training_utils import (
    ROOT,
    encode_labels,
    load_config,
    load_dataset,
    load_raw,
    split_corrected,
    split_legacy_unstratified,
)

N_BINS = 15
TEMPERATURE_GRID = np.arange(0.05, 5.01, 0.05)
MIN_PREDICTION_MATCH = 0.995
MODEL_FILES = {
    "svm": ["results/SVM/svm_model.joblib", "results/SVM/tfidf_vectorizer.joblib"],
    "lstm": ["results/LSTM/lstm_model.pt", "results/LSTM/vocab.json", "results/LSTM/config.json"],
    "bert": ["results/BERT/model.safetensors", "results/BERT/config.json"],
}
CACHE_DIR = ROOT / "training_output"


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


def _svm_scores(texts: list[str]) -> np.ndarray:
    model_dir = ROOT / "results" / "SVM"
    model = joblib.load(model_dir / "svm_model.joblib")
    vectorizer = joblib.load(model_dir / "tfidf_vectorizer.joblib")
    vectors = vectorizer.transform([clean_text(text) for text in texts])
    return np.asarray(model.decision_function(vectors))


def _lstm_scores(texts: list[str]) -> np.ndarray:
    import torch
    import torch.nn as nn

    model_dir = ROOT / "results" / "LSTM"
    vocab = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    max_length = int(config.get("max_length", 256))

    class LSTMClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(config["vocab_size"], config["embed_dim"], padding_idx=0)
            self.lstm = nn.LSTM(config["embed_dim"], config["hidden_dim"], batch_first=True)
            self.fc = nn.Linear(config["hidden_dim"], config["output_dim"])

        def forward(self, inputs, lengths):
            # Packing matters: without it, hidden[-1] on a padded batch reflects trailing pad-zero
            # steps too, which biases scores by batch composition -- see lstm.py's docstring.
            embedded = self.embedding(inputs)
            packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, (hidden, _) = self.lstm(packed)
            return self.fc(hidden[-1])

    model = LSTMClassifier()
    model.load_state_dict(torch.load(model_dir / "lstm_model.pt", map_location="cpu", weights_only=True))
    model.eval()

    batches = []
    with torch.inference_mode():
        for start in range(0, len(texts), 128):
            batch = texts[start : start + 128]
            sequences = [
                torch.tensor([vocab.get(token, 1) for token in re.findall(r"\b\w+\b", text.lower())][:max_length] or [1])
                for text in batch
            ]
            lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
            padded = nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=0)
            batches.append(model(padded, lengths).numpy())
            print(f"  LSTM scoring: {min(start + 128, len(texts))}/{len(texts)}", end="\r")
    print()
    return np.concatenate(batches, axis=0)


def _bert_scores(texts: list[str]) -> np.ndarray:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = ROOT / "results" / "BERT"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    model.eval()

    # Sorting by length lets each batch pad to its own longest text instead of the global maximum.
    order = np.argsort([len(text) for text in texts])
    scores = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(order), 32):
            indices = order[start : start + 32]
            encoded = tokenizer(
                [texts[i] for i in indices], truncation=True, padding=True, max_length=128, return_tensors="pt"
            )
            scores[indices] = model(**encoded).logits.numpy()
            print(f"  BERT scoring: {min(start + 32, len(texts))}/{len(texts)}", end="\r")
    print()
    return scores


SCORERS = {"svm": _svm_scores, "lstm": _lstm_scores, "bert": _bert_scores}


def _fingerprint(name: str) -> str:
    """Identify the exact model files, so cached scores are never reused after retraining."""
    parts = []
    for relative in MODEL_FILES[name]:
        stat = (ROOT / relative).stat()
        parts.append(f"{relative}:{stat.st_size}:{int(stat.st_mtime)}")
    return "|".join(parts)


def _cached_scores(name: str, texts: list[str], rescore: bool) -> np.ndarray:
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"scores_{name}.npz"
    fingerprint = _fingerprint(name)
    if cache.exists() and not rescore:
        stored = np.load(cache, allow_pickle=False)
        if str(stored["fingerprint"]) == fingerprint and stored["scores"].shape[0] == len(texts):
            print(f"  using cached {name.upper()} scores ({cache.name})")
            return stored["scores"]
    scores = SCORERS[name](texts)
    np.savez(cache, scores=scores, fingerprint=np.array(fingerprint))
    return scores


def validation_rows(name: str, raw: pd.DataFrame, usable: pd.DataFrame, config: dict) -> tuple[np.ndarray, list[str]]:
    """Row ids and texts of the validation set this model's saved predictions describe."""
    if name == "bert":
        ids = split_legacy_unstratified(raw, config)
        # The original BERT run stringified missing statements, so they were scored as the text "nan".
        texts = raw["statement"].loc[ids].fillna("nan").astype(str).tolist()
    else:
        _train_ids, ids = split_corrected(usable, config)
        texts = usable["statement"].loc[ids].tolist()
    return ids, texts


def calibrate_model(
    name: str, scores: np.ndarray, true_labels: np.ndarray, saved_predictions: np.ndarray, seed: int = 42
) -> dict:
    predicted = scores.argmax(axis=1)
    match = float((predicted == saved_predictions).mean())
    if match < MIN_PREDICTION_MATCH:
        raise ValueError(
            f"{name}: scores reproduce only {match:.2%} of the saved predictions (need {MIN_PREDICTION_MATCH:.1%}). "
            "The weights, preprocessing or validation split differ from what the benchmark used."
        )
    correct = predicted == true_labels

    fit_rows, report_rows = train_test_split(
        np.arange(len(true_labels)), test_size=0.5, random_state=seed, stratify=true_labels
    )
    temperature = _best_temperature(scores[fit_rows], correct[fit_rows])
    ece_before, reliability_before = _expected_calibration_error(
        _softmax(scores[report_rows], 1.0).max(axis=1), correct[report_rows]
    )
    ece_after, reliability_after = _expected_calibration_error(
        _softmax(scores[report_rows], temperature).max(axis=1), correct[report_rows]
    )
    return {
        "model": name.upper(),
        "temperature": temperature,
        "samples": int(len(true_labels)),
        "samples_fit": int(len(fit_rows)),
        "samples_reported": int(len(report_rows)),
        "accuracy_on_this_split": round(float(correct.mean()), 4),
        "prediction_match_with_saved": round(match, 4),
        "ece_before": ece_before,
        "ece_after": ece_after,
        "improvement": round(ece_before - ece_after, 4),
        "reliability_before": reliability_before,
        "reliability_after": reliability_after,
        "method": f"temperature scaling, grid-searched over T in [{TEMPERATURE_GRID[0]:.2f}, {TEMPERATURE_GRID[-1]:.2f}] "
        "to minimize expected calibration error on half of the validation rows; ECE is reported on the other, "
        "untouched half. Argmax (and therefore accuracy/macro-F1) is unchanged",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rescore", action="store_true", help="ignore cached scores and run inference again")
    parser.add_argument("--models", nargs="+", choices=sorted(SCORERS), default=list(SCORERS))
    parser.add_argument(
        "--write-predictions",
        action="store_true",
        help="rewrite preds/val_predictions_<model>.csv from the shipped weights' own scores. Use only when the "
        "committed predictions are known not to describe the committed weights (the benchmark must measure "
        "the model that is deployed); the prediction-match guard is then skipped and the old agreement is printed",
    )
    args = parser.parse_args()

    config = load_config()
    raw = load_raw()
    usable = load_dataset()
    report_dir = ROOT / "reports"
    report_dir.mkdir(exist_ok=True)

    for name in args.models:
        ids, texts = validation_rows(name, raw, usable, config)
        true_labels = encode_labels(raw.loc[ids, "status"], config["labels"])
        prediction_path = ROOT / "preds" / f"val_predictions_{name}.csv"
        saved = pd.read_csv(prediction_path)
        if len(saved) != len(ids) or not np.array_equal(saved["true_label"].to_numpy(), true_labels):
            raise ValueError(f"{name}: saved predictions do not describe the reproduced validation split.")
        print(f"Scoring {name.upper()} on {len(texts)} validation statements...")
        scores = _cached_scores(name, texts, args.rescore)
        if args.write_predictions:
            predicted = scores.argmax(axis=1)
            previous = float((predicted == saved["predicted_label"].to_numpy()).mean())
            pd.DataFrame({"true_label": true_labels, "predicted_label": predicted, "row_id": ids}).to_csv(
                prediction_path, index=False
            )
            print(
                f"  rewrote {prediction_path.relative_to(ROOT)}: the previous file agreed with the shipped weights "
                f"on only {previous:.2%} of rows (accuracy {float((saved['predicted_label'] == saved['true_label']).mean()):.4f} "
                f"-> {float((predicted == true_labels).mean()):.4f})"
            )
            saved = pd.read_csv(prediction_path)
        result = calibrate_model(name, scores, true_labels, saved["predicted_label"].to_numpy(), config["random_seed"])
        (report_dir / f"calibration_{name}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(
            f"  {name.upper()}: accuracy={result['accuracy_on_this_split']}, T={result['temperature']}, "
            f"held-out ECE {result['ece_before']} -> {result['ece_after']}"
        )
    print(f"\nCalibration reports written to {report_dir}")


if __name__ == "__main__":
    main()
