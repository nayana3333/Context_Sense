"""Lazy, truthful model registry and real inference implementations."""

from __future__ import annotations

import json
import os
import re
from threading import Lock
from typing import Any

import joblib
import numpy as np

from .errors import ModelUnavailableError, UnknownModelError
from .semantic_policy import short_text_semantic_hint

LABELS = ["Anxiety", "Bipolar", "Depression", "Normal", "Personality disorder", "Stress", "Suicidal"]


def clean_text(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", str(text).lower()).strip()


def _softmax(values: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = values / temperature
    shifted = scaled - np.max(scaled)
    exp = np.exp(shifted)
    return exp / exp.sum()


def _load_temperature(base_dir: str, name: str) -> float:
    """Read a temperature fitted by calibrate.py, or 1.0 (no-op) if the
    optional calibration report hasn't been generated for this model yet.
    """
    path = os.path.join(base_dir, "reports", f"calibration_{name}.json")
    if not os.path.exists(path):
        return 1.0
    with open(path, encoding="utf-8") as handle:
        return float(json.load(handle)["temperature"])


def _confidence_type(base_label: str, temperature: float) -> str:
    if temperature == 1.0:
        return f"{base_label} (not calibrated probability)"
    return f"temperature-scaled {base_label} (T={temperature}, fit to minimize validation ECE; still not a clinical probability)"


class SVMPredictor:
    version = "legacy-svm-v1"

    def __init__(self, base_dir: str):
        model_dir = os.path.join(base_dir, "results", "SVM")
        self.model = joblib.load(os.path.join(model_dir, "svm_model.joblib"))
        self.vectorizer = joblib.load(os.path.join(model_dir, "tfidf_vectorizer.joblib"))
        self.temperature = _load_temperature(base_dir, "svm")

    def predict(self, text: str) -> dict:
        vector = self.vectorizer.transform([clean_text(text)])
        encoded = int(self.model.predict(vector)[0])
        decision = np.asarray(self.model.decision_function(vector))[0]
        probabilities = _softmax(decision, self.temperature)
        top_indices = np.argsort(probabilities)[::-1][:3]

        feature_names = self.vectorizer.get_feature_names_out()
        row = vector.tocoo()
        contributions = []
        if hasattr(self.model, "coef_"):
            weights = self.model.coef_[encoded]
            ranked = sorted(
                (
                    (feature_names[index], float(value * weights[index]))
                    for index, value in zip(row.col, row.data, strict=False)
                ),
                key=lambda item: abs(item[1]),
                reverse=True,
            )
            contributions = [{"term": term, "contribution": round(value, 4)} for term, value in ranked[:5] if value > 0]

        return {
            "model": "SVM",
            "model_version": self.version,
            "encoded": encoded,
            "label": LABELS[encoded],
            "confidence": round(float(probabilities[encoded]), 4),
            "confidence_type": _confidence_type("softmax-normalized decision score", self.temperature),
            "top_predictions": [
                {"label": LABELS[int(index)], "score": round(float(probabilities[index]), 4)} for index in top_indices
            ],
            "explanation": {"method": "TF-IDF feature contribution", "top_terms": contributions},
        }


class LSTMClassifierLoader:
    version = "legacy-lstm-v1"

    def __init__(self, base_dir: str):
        try:
            import torch
            import torch.nn as nn
        except (ImportError, OSError) as exc:
            raise ModelUnavailableError(f"LSTM runtime is unavailable: {exc}") from exc

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_dir = os.path.join(base_dir, "results", "LSTM")
        vocab_path = os.path.join(model_dir, "vocab.json")
        config_path = os.path.join(model_dir, "config.json")
        if not os.path.exists(vocab_path) or not os.path.exists(config_path):
            raise ModelUnavailableError(
                "LSTM bundle is incomplete; run tools/package_legacy_artifacts.py to create vocab.json and config.json."
            )
        with open(vocab_path, encoding="utf-8") as handle:
            self.vocab = json.load(handle)
        with open(config_path, encoding="utf-8") as handle:
            config = json.load(handle)

        class LSTMClassifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(config["vocab_size"], config["embed_dim"], padding_idx=0)
                self.lstm = nn.LSTM(config["embed_dim"], config["hidden_dim"], batch_first=True)
                self.fc = nn.Linear(config["hidden_dim"], config["output_dim"])

            def forward(self, inputs, lengths):
                embedded = self.embedding(inputs)
                packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
                _, (hidden, _) = self.lstm(packed)
                return self.fc(hidden[-1])

        self.model = LSTMClassifier().to(self.device)
        state = torch.load(os.path.join(model_dir, "lstm_model.pt"), map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        self.temperature = _load_temperature(base_dir, "lstm")

    def predict(self, text: str) -> dict:
        tokens = re.findall(r"\b\w+\b", text.lower()) or ["<UNK>"]
        sequence = [self.vocab.get(token, 1) for token in tokens]
        inputs = self.torch.tensor([sequence], dtype=self.torch.long, device=self.device)
        lengths = self.torch.tensor([len(sequence)], dtype=self.torch.long)
        with self.torch.inference_mode():
            probabilities = self.torch.softmax(self.model(inputs, lengths) / self.temperature, dim=1)[0].cpu().numpy()
        encoded = int(np.argmax(probabilities))
        top_indices = np.argsort(probabilities)[::-1][:3]
        return {
            "model": "LSTM",
            "model_version": self.version,
            "encoded": encoded,
            "label": LABELS[encoded],
            "confidence": round(float(probabilities[encoded]), 4),
            "confidence_type": _confidence_type("model softmax score", self.temperature),
            "top_predictions": [
                {"label": LABELS[int(index)], "score": round(float(probabilities[index]), 4)} for index in top_indices
            ],
            "explanation": self._explain(inputs, tokens, encoded),
        }

    def _explain(self, inputs, tokens: list[str], encoded: int) -> dict:
        """Gradient x input saliency: a fresh grad-enabled forward pass, kept
        separate from the inference_mode path above so the tested prediction
        logic is untouched. torch.autograd.grad (not .backward()) is used so
        no gradient state is written onto shared model parameters -- required
        for correctness under Waitress's multi-threaded serving.
        """
        embedded = self.model.embedding(inputs)
        _, (hidden, _) = self.model.lstm(embedded)
        logits = self.model.fc(hidden[-1])
        (grad,) = self.torch.autograd.grad(logits[0, encoded], embedded)
        saliency = (grad[0] * embedded[0]).sum(dim=-1).detach().cpu().numpy()
        ranked = sorted(zip(tokens, saliency, strict=False), key=lambda item: abs(item[1]), reverse=True)[:5]
        return {
            "method": "gradient x input saliency (token-level)",
            "top_terms": [{"term": token, "contribution": round(float(score), 4)} for token, score in ranked],
        }


class BERTPredictor:
    version = "legacy-bert-v1"

    def __init__(self, base_dir: str):
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except (ImportError, OSError) as exc:
            raise ModelUnavailableError(f"BERT runtime is unavailable: {exc}") from exc

        model_dir = os.path.join(base_dir, "results", "BERT")
        tokenizer_files = ("tokenizer.json", "vocab.txt")
        if not any(os.path.exists(os.path.join(model_dir, name)) for name in tokenizer_files):
            raise ModelUnavailableError(
                "BERT tokenizer is missing; run tools/package_legacy_artifacts.py with network access once."
            )
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True).to(
            self.device
        )
        self.model.eval()
        self.temperature = _load_temperature(base_dir, "bert")

    def predict(self, text: str) -> dict:
        inputs = self.tokenizer(text, truncation=True, padding=True, max_length=128, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            probabilities = self.torch.softmax(self.model(**inputs).logits / self.temperature, dim=1)[0].cpu().numpy()
        encoded = int(np.argmax(probabilities))
        top_indices = np.argsort(probabilities)[::-1][:3]
        return {
            "model": "BERT",
            "model_version": self.version,
            "encoded": encoded,
            "label": LABELS[encoded],
            "confidence": round(float(probabilities[encoded]), 4),
            "confidence_type": _confidence_type("model softmax score", self.temperature),
            "top_predictions": [
                {"label": LABELS[int(index)], "score": round(float(probabilities[index]), 4)} for index in top_indices
            ],
            "explanation": self._explain(inputs, encoded),
        }

    def _explain(self, inputs: dict, encoded: int) -> dict:
        """Gradient x input saliency over WordPiece tokens, via a fresh
        grad-enabled forward pass (see LSTMClassifierLoader._explain for why
        torch.autograd.grad is used instead of .backward()).
        """
        embedding_layer = self.model.get_input_embeddings()
        input_ids = inputs["input_ids"]
        input_embeds = embedding_layer(input_ids)
        outputs = self.model(inputs_embeds=input_embeds, attention_mask=inputs.get("attention_mask"))
        (grad,) = self.torch.autograd.grad(outputs.logits[0, encoded], input_embeds)
        saliency = (grad[0] * input_embeds[0]).sum(dim=-1).detach().cpu().numpy()
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])
        special = set(self.tokenizer.all_special_tokens)
        pairs = [(token.replace("##", ""), score) for token, score in zip(tokens, saliency, strict=False) if token not in special]
        ranked = sorted(pairs, key=lambda item: abs(item[1]), reverse=True)[:5]
        return {
            "method": "gradient x input saliency (token-level)",
            "top_terms": [{"term": token, "contribution": round(float(score), 4)} for token, score in ranked],
        }


class ModelRegistry:
    _definitions = {
        "svm": ("SVM", SVMPredictor, ("results/SVM/svm_model.joblib", "results/SVM/tfidf_vectorizer.joblib")),
        "lstm": (
            "LSTM",
            LSTMClassifierLoader,
            ("results/LSTM/lstm_model.pt", "results/LSTM/vocab.json", "results/LSTM/config.json"),
        ),
        "bert": (
            "BERT",
            BERTPredictor,
            ("results/BERT/model.safetensors", "results/BERT/config.json", "results/BERT/tokenizer.json"),
        ),
    }
    _benchmarks = {
        "bert": {"accuracy": 0.8360, "macro_f1": 0.8106, "weighted_f1": 0.8367, "cohen_kappa": 0.7871},
        "svm": {"accuracy": 0.7699, "macro_f1": 0.7306, "weighted_f1": 0.7688, "cohen_kappa": 0.7008},
        "lstm": {"accuracy": 0.7548, "macro_f1": 0.7057, "weighted_f1": 0.7562, "cohen_kappa": 0.6799},
    }

    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self._instances: dict[str, Any] = {}
        self._failures: dict[str, str] = {}
        self._lock = Lock()

    def _load(self, name: str):
        if name not in self._definitions:
            choices = ("contextsense", *self._definitions)
            raise UnknownModelError(f"Unknown model '{name}'. Choose one of: {', '.join(choices)}.")
        if name in self._instances:
            return self._instances[name]
        with self._lock:
            if name in self._instances:
                return self._instances[name]
            try:
                self._instances[name] = self._definitions[name][1](self.base_dir)
                self._failures.pop(name, None)
            except ModelUnavailableError as exc:
                self._failures[name] = str(exc)
                raise
            except Exception as exc:
                self._failures[name] = str(exc)
                raise ModelUnavailableError(f"{self._definitions[name][0]} could not be loaded: {exc}") from exc
        return self._instances[name]

    def predict(self, name: str, text: str) -> dict:
        if name == "contextsense":
            return self._predict_recommended(text)
        return self._load(name).predict(text)

    def _predict_recommended(self, text: str) -> dict:
        outputs = []
        failures = []
        for model_name in ("svm", "lstm", "bert"):
            try:
                outputs.append(self._load(model_name).predict(text))
            except ModelUnavailableError as exc:
                failures.append({"model": model_name, "reason": str(exc)})
        if not outputs:
            raise ModelUnavailableError("No constituent model is available for the ContextSense policy.")

        aggregate = {label: 0.0 for label in LABELS}
        for output in outputs:
            for prediction in output["top_predictions"]:
                aggregate[prediction["label"]] += prediction["score"] / len(outputs)

        hint = short_text_semantic_hint(text)
        policy_applied = "weighted_model_ensemble"
        matched_cues = []
        if hint:
            label = hint["label"]
            matched_cues = hint["matched_cues"]
            policy_applied = "short_text_semantic_guardrail"
            # A conservative score communicates policy certainty without claiming a calibrated probability.
            confidence = 0.85
            aggregate[label] = max(aggregate[label], confidence)
        else:
            label = max(aggregate, key=aggregate.get)
            confidence = aggregate[label]

        encoded = LABELS.index(label)
        ranked = sorted(aggregate.items(), key=lambda item: item[1], reverse=True)[:3]
        explanation_terms = [{"term": cue, "contribution": 1.0} for cue in matched_cues]
        return {
            "model": "ContextSense",
            "model_version": "recommended-policy-v1",
            "encoded": encoded,
            "label": label,
            "confidence": round(float(confidence), 4),
            "confidence_type": "policy score (not a calibrated probability)",
            "top_predictions": [
                {"label": candidate, "score": round(float(score), 4)} for candidate, score in ranked
            ],
            "explanation": {
                "method": policy_applied.replace("_", " "),
                "top_terms": explanation_terms,
            },
            "decision_policy": {
                "name": policy_applied,
                "transparent_override": bool(hint),
                "matched_cues": matched_cues,
                "constituent_predictions": [
                    {"model": output["model"], "label": output["label"], "score": output["confidence"]}
                    for output in outputs
                ],
                "unavailable_models": failures,
            },
        }

    def warmup(self, name: str) -> None:
        self._load(name)

    def statuses(self) -> list[dict]:
        component_statuses = []
        for key, (display_name, _loader, artifacts) in self._definitions.items():
            missing = [path for path in artifacts if not os.path.exists(os.path.join(self.base_dir, path))]
            available = not missing and key not in self._failures
            status = {
                "id": key,
                "name": display_name,
                "available": available,
                "loaded": key in self._instances,
                "runtime_state": "error"
                if key in self._failures
                else "loaded"
                if key in self._instances
                else "not_loaded",
                "artifacts_complete": not missing,
                "benchmark": self._benchmarks[key],
            }
            if missing:
                status["reason"] = f"Missing artifacts: {', '.join(missing)}"
            elif key in self._failures:
                status["reason"] = self._failures[key]
            component_statuses.append(status)
        configured_components = sum(item["artifacts_complete"] for item in component_statuses)
        recommended = {
            "id": "contextsense",
            "name": "ContextSense (Recommended)",
            "available": configured_components > 0,
            "loaded": any(item["loaded"] for item in component_statuses),
            "runtime_state": "loaded" if any(item["loaded"] for item in component_statuses) else "not_loaded",
            "artifacts_complete": configured_components == len(component_statuses),
            "reason": "Transparent ensemble with narrow short-text semantic guardrails.",
        }
        return [recommended, *component_statuses]

    def benchmarks(self) -> list[dict]:
        return [
            {"model": name.upper(), **metrics, "source": f"preds/val_predictions_{name}.csv", "split": "70/30 seed=42"}
            for name, metrics in self._benchmarks.items()
        ]
