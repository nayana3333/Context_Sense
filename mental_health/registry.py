"""Lazy, truthful model registry and real inference implementations."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Iterable
from threading import Lock
from typing import Any

import joblib
import numpy as np

from .errors import ModelUnavailableError, UnknownModelError
from .semantic_policy import short_text_semantic_hint
from .text import STOPWORDS

LABELS = ["Anxiety", "Bipolar", "Depression", "Normal", "Personality disorder", "Stress", "Suicidal"]
COMPONENT_MODELS = ("svm", "lstm", "bert")
GUARDRAIL_CONFIDENCE = 0.85
LSTM_DEFAULT_MAX_LENGTH = 256
BERT_MAX_LENGTH = 128
TOP_TERMS = 5

logger = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", str(text).lower()).strip()


def _softmax(values: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = values / temperature
    shifted = scaled - np.max(scaled)
    exp = np.exp(shifted)
    return exp / exp.sum()


def _load_temperature(base_dir: str, name: str) -> float:
    """Read a temperature fitted by calibrate.py, or 1.0 (a no-op) if no usable report exists."""
    path = os.path.join(base_dir, "reports", f"calibration_{name}.json")
    if not os.path.exists(path):
        return 1.0
    try:
        with open(path, encoding="utf-8") as handle:
            temperature = float(json.load(handle)["temperature"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Ignoring unreadable calibration report %s: %s", path, exc)
        return 1.0
    if not np.isfinite(temperature) or temperature <= 0:
        logger.warning("Ignoring non-positive temperature %r in %s", temperature, path)
        return 1.0
    return temperature


def _confidence_type(base_label: str, temperature: float) -> str:
    if temperature == 1.0:
        return f"{base_label} (not calibrated probability)"
    return f"temperature-scaled {base_label} (T={temperature}, fit to minimize validation ECE; still not a clinical probability)"


def _assert_real_weights(path: str, label: str) -> None:
    """Fail with an actionable message if a weights file is an un-pulled Git LFS pointer.

    A pointer is a ~130-byte text file; loading it otherwise fails deep inside PyTorch or
    safetensors with an error that does not mention LFS at all.
    """
    try:
        with open(path, "rb") as handle:
            head = handle.read(48)
    except OSError:
        return  # missing files are reported separately, as incomplete artifacts
    if head.startswith(b"version https://git-lfs"):
        raise ModelUnavailableError(
            f"{label} weights are a Git LFS pointer, not the real file; run `git lfs pull` (or enable LFS "
            "in your build) before starting the service."
        )


def _prediction(
    model: str, version: str, probabilities: np.ndarray, confidence_type: str, explanation: dict
) -> dict:
    """Build the common prediction payload from a full probability vector."""
    encoded = int(np.argmax(probabilities))
    top_indices = np.argsort(probabilities)[::-1][:3]
    return {
        "model": model,
        "model_version": version,
        "encoded": encoded,
        "label": LABELS[encoded],
        "confidence": round(float(probabilities[encoded]), 4),
        "confidence_type": confidence_type,
        "top_predictions": [
            {"label": LABELS[int(index)], "score": round(float(probabilities[index]), 4)} for index in top_indices
        ],
        "class_scores": {label: round(float(score), 4) for label, score in zip(LABELS, probabilities, strict=True)},
        "explanation": explanation,
    }


def _rank_terms(pairs: Iterable[tuple[str, float]], *, drop_stopwords: bool = False) -> list[dict]:
    """Top contributors by magnitude. Stopword filtering (neural saliency only) falls back to the
    unfiltered ranking when every token would be removed, so the list is never silently empty."""
    pairs = list(pairs)
    if drop_stopwords:
        pairs = [pair for pair in pairs if pair[0].lower() not in STOPWORDS] or pairs
    ranked = sorted(pairs, key=lambda item: abs(item[1]), reverse=True)[:TOP_TERMS]
    return [{"term": term, "contribution": round(float(score), 4)} for term, score in ranked]


def merge_wordpieces(tokens: list[str], scores: Iterable[float], special: set[str]) -> list[tuple[str, float]]:
    """Fold WordPiece fragments back into whole words, summing their saliency.

    ``["un", "##able"]`` becomes one word ``unable`` so the explanation shows words a person
    recognises rather than sub-word fragments. Special tokens and pure punctuation are dropped.
    """
    words: list[list] = []
    for token, score in zip(tokens, scores, strict=True):
        if token in special:
            continue
        if token.startswith("##") and words:
            words[-1][0] += token[2:]
            words[-1][1] += float(score)
        else:
            words.append([token, float(score)])
    return [(word, score) for word, score in words if any(character.isalnum() for character in word)]


def _artifact_version(metadata_path: str, default: str) -> str:
    """Version string recorded by the training script next to the artifact, else the built-in default."""
    try:
        with open(metadata_path, encoding="utf-8") as handle:
            return str(json.load(handle).get("version", default))
    except (OSError, ValueError):
        return default


class SVMPredictor:
    version = "svm-v2"

    def __init__(self, base_dir: str):
        model_dir = os.path.join(base_dir, "results", "SVM")
        self.version = _artifact_version(os.path.join(model_dir, "metadata.json"), self.version)
        self.model = joblib.load(os.path.join(model_dir, "svm_model.joblib"))
        self.vectorizer = joblib.load(os.path.join(model_dir, "tfidf_vectorizer.joblib"))
        self.temperature = _load_temperature(base_dir, "svm")

    def predict(self, text: str) -> dict:
        vector = self.vectorizer.transform([clean_text(text)])
        decision = np.asarray(self.model.decision_function(vector))[0]
        probabilities = _softmax(decision, self.temperature)
        encoded = int(np.argmax(decision))

        contributions: list[tuple[str, float]] = []
        if hasattr(self.model, "coef_"):
            feature_names = self.vectorizer.get_feature_names_out()
            weights = self.model.coef_[encoded]
            row = vector.tocoo()
            contributions = [
                (feature_names[index], float(value * weights[index]))
                for index, value in zip(row.col, row.data, strict=False)
                if value * weights[index] > 0
            ]
        return _prediction(
            "SVM",
            self.version,
            probabilities,
            _confidence_type("softmax-normalized decision score", self.temperature),
            {"method": "TF-IDF feature contribution", "top_terms": _rank_terms(contributions)},
        )


class LSTMClassifierLoader:
    version = "lstm-v2"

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
            raise ModelUnavailableError("LSTM bundle is incomplete; retrain it with `python lstm.py`.")
        _assert_real_weights(os.path.join(model_dir, "lstm_model.pt"), "LSTM")
        with open(vocab_path, encoding="utf-8") as handle:
            self.vocab = json.load(handle)
        with open(config_path, encoding="utf-8") as handle:
            config = json.load(handle)
        self.version = str(config.get("version", self.version))
        # Inference truncates to the same length the model was trained with.
        self.max_length = int(config.get("max_length", LSTM_DEFAULT_MAX_LENGTH))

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
        tokens = (re.findall(r"\b\w+\b", text.lower()) or ["<UNK>"])[: self.max_length]
        sequence = [self.vocab.get(token, 1) for token in tokens]
        inputs = self.torch.tensor([sequence], dtype=self.torch.long, device=self.device)
        lengths = self.torch.tensor([len(sequence)], dtype=self.torch.long)
        with self.torch.inference_mode():
            probabilities = self.torch.softmax(self.model(inputs, lengths) / self.temperature, dim=1)[0].cpu().numpy()
        encoded = int(np.argmax(probabilities))
        return _prediction(
            "LSTM",
            self.version,
            probabilities,
            _confidence_type("model softmax score", self.temperature),
            self._explain(inputs, tokens, encoded),
        )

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
        return {
            "method": "gradient x input saliency (token-level)",
            "top_terms": _rank_terms(zip(tokens, saliency, strict=True), drop_stopwords=True),
        }


class BERTPredictor:
    version = "bert-v1"

    def __init__(self, base_dir: str):
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except (ImportError, OSError) as exc:
            raise ModelUnavailableError(f"BERT runtime is unavailable: {exc}") from exc

        model_dir = os.path.join(base_dir, "results", "BERT")
        _assert_real_weights(os.path.join(model_dir, "model.safetensors"), "BERT")
        tokenizer_files = ("tokenizer.json", "vocab.txt")
        if not any(os.path.exists(os.path.join(model_dir, name)) for name in tokenizer_files):
            raise ModelUnavailableError("BERT tokenizer files are missing from results/BERT.")
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True).to(
            self.device
        )
        self.model.eval()
        self.temperature = _load_temperature(base_dir, "bert")

    def predict(self, text: str) -> dict:
        inputs = self.tokenizer(text, truncation=True, padding=True, max_length=BERT_MAX_LENGTH, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            probabilities = self.torch.softmax(self.model(**inputs).logits / self.temperature, dim=1)[0].cpu().numpy()
        encoded = int(np.argmax(probabilities))
        return _prediction(
            "BERT",
            self.version,
            probabilities,
            _confidence_type("model softmax score", self.temperature),
            self._explain(inputs, encoded),
        )

    def _explain(self, inputs: dict, encoded: int) -> dict:
        """Gradient x input saliency over whole words, via a fresh grad-enabled
        forward pass (see LSTMClassifierLoader._explain for why
        torch.autograd.grad is used instead of .backward()). WordPiece fragments
        are merged back into words and punctuation is dropped.
        """
        input_ids = inputs["input_ids"]
        input_embeds = self.model.get_input_embeddings()(input_ids)
        outputs = self.model(inputs_embeds=input_embeds, attention_mask=inputs.get("attention_mask"))
        (grad,) = self.torch.autograd.grad(outputs.logits[0, encoded], input_embeds)
        saliency = (grad[0] * input_embeds[0]).sum(dim=-1).detach().cpu().numpy()
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])
        words = merge_wordpieces(tokens, saliency, set(self.tokenizer.all_special_tokens))
        return {"method": "gradient x input saliency (token-level)", "top_terms": _rank_terms(words, drop_stopwords=True)}


def _merge_explanations(outputs: list[dict]) -> tuple[list[dict], dict[str, list[dict]]]:
    """Combine per-model contributors into one ranked list.

    TF-IDF weights and gradient x input saliency live on different scales, so each model's
    contributions are first divided by its own largest magnitude (giving -1..1) and then summed
    per word. The un-merged per-model lists are returned too, so nothing is hidden.
    """
    by_model: dict[str, list[dict]] = {}
    combined: dict[str, dict] = {}
    for output in outputs:
        terms = output["explanation"].get("top_terms", [])
        by_model[output["model"]] = terms
        peak = max((abs(item["contribution"]) for item in terms), default=0.0)
        if peak == 0:
            continue
        for item in terms:
            entry = combined.setdefault(item["term"].lower(), {"term": item["term"], "contribution": 0.0, "models": []})
            entry["contribution"] += item["contribution"] / peak
            entry["models"].append(output["model"])
    ranked = sorted(combined.values(), key=lambda entry: abs(entry["contribution"]), reverse=True)[:TOP_TERMS]
    return [{**entry, "contribution": round(entry["contribution"], 4)} for entry in ranked], by_model


def _apply_guardrail(probabilities: np.ndarray, label: str) -> np.ndarray:
    """Raise ``label`` to at least GUARDRAIL_CONFIDENCE and rescale the rest so the vector still sums to 1."""
    index = LABELS.index(label)
    target = max(float(probabilities[index]), GUARDRAIL_CONFIDENCE)
    adjusted = probabilities.copy()
    others = 1.0 - float(probabilities[index])
    scale = (1.0 - target) / others if others > 0 else 0.0
    adjusted *= scale
    adjusted[index] = target
    return adjusted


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
    # Fallback only: the live numbers are read from reports/evaluation_summary.json (see _load_benchmarks).
    _fallback_benchmarks = {
        "bert": {"accuracy": 0.8228, "macro_f1": 0.8044, "weighted_f1": 0.8229, "cohen_kappa": 0.7698},
        "svm": {"accuracy": 0.7699, "macro_f1": 0.7306, "weighted_f1": 0.7688, "cohen_kappa": 0.7008},
        "lstm": {"accuracy": 0.7548, "macro_f1": 0.7057, "weighted_f1": 0.7562, "cohen_kappa": 0.6799},
    }

    def __init__(self, base_dir: str, enabled: Iterable[str] | None = None):
        self.base_dir = base_dir
        requested = tuple(COMPONENT_MODELS if enabled is None else (name.strip().lower() for name in enabled))
        unknown = [name for name in requested if name not in self._definitions]
        if unknown:
            raise ValueError(f"Unknown model(s) in ENABLED_MODELS: {', '.join(unknown)}")
        self.enabled = tuple(name for name in COMPONENT_MODELS if name in requested)
        self._instances: dict[str, Any] = {}
        self._failures: dict[str, str] = {}
        self._lock = Lock()
        self._benchmarks = self._load_benchmarks()

    def _load_benchmarks(self) -> dict[str, dict]:
        benchmarks = {name: dict(values) for name, values in self._fallback_benchmarks.items()}
        path = os.path.join(self.base_dir, "reports", "evaluation_summary.json")
        try:
            with open(path, encoding="utf-8") as handle:
                summary = json.load(handle)
            for entry in summary["models"]:
                key = entry["model"].lower()
                if key in benchmarks:
                    benchmarks[key] = {
                        "accuracy": entry["accuracy"],
                        "macro_f1": entry["macro_f1"],
                        "weighted_f1": entry["weighted_f1"],
                        "cohen_kappa": entry["cohen_kappa"],
                        "samples": entry.get("samples"),
                    }
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Using built-in benchmark fallback (%s: %s)", path, exc)
        return benchmarks

    def _load(self, name: str):
        if name not in self._definitions:
            choices = ("contextsense", *self._definitions)
            raise UnknownModelError(f"Unknown model '{name}'. Choose one of: {', '.join(choices)}.")
        if name not in self.enabled:
            raise ModelUnavailableError(
                f"{self._definitions[name][0]} is disabled on this deployment (see ENABLED_MODELS)."
            )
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
        for model_name in self.enabled:
            try:
                outputs.append(self._load(model_name).predict(text))
            except ModelUnavailableError as exc:
                failures.append({"model": model_name, "reason": exc.message})
        if not outputs:
            raise ModelUnavailableError("No constituent model is available for the ContextSense policy.")

        # Mean of the full probability vectors (every class, not just each model's top three).
        probabilities = np.mean(
            [[output["class_scores"][label] for label in LABELS] for output in outputs], axis=0
        )
        probabilities = probabilities / probabilities.sum()

        hint = short_text_semantic_hint(text)
        policy_applied = "mean_probability_ensemble"
        matched_cues: list[str] = []
        merged_terms, by_model = _merge_explanations(outputs)
        explanation_terms = merged_terms
        if hint:
            matched_cues = hint["matched_cues"]
            policy_applied = "short_text_semantic_guardrail"
            probabilities = _apply_guardrail(probabilities, hint["label"])
            explanation_terms = [{"term": cue, "contribution": 1.0, "models": ["guardrail"]} for cue in matched_cues]

        result = _prediction(
            "ContextSense",
            "recommended-policy-v1",
            probabilities,
            "policy score (not a calibrated probability)",
            {
                "method": policy_applied.replace("_", " "),
                "top_terms": explanation_terms,
                "by_model": by_model,
            },
        )
        result["decision_policy"] = {
            "name": policy_applied,
            "transparent_override": bool(hint),
            "matched_cues": matched_cues,
            "constituent_predictions": [
                {"model": output["model"], "label": output["label"], "score": output["confidence"]}
                for output in outputs
            ],
            "unavailable_models": failures,
        }
        return result

    def warmup(self, name: str) -> None:
        self._load(name)

    def statuses(self) -> list[dict]:
        component_statuses = []
        for key, (display_name, _loader, artifacts) in self._definitions.items():
            missing = [path for path in artifacts if not os.path.exists(os.path.join(self.base_dir, path))]
            enabled = key in self.enabled
            available = enabled and not missing and key not in self._failures
            status = {
                "id": key,
                "name": display_name,
                "enabled": enabled,
                "available": available,
                "loaded": key in self._instances,
                "runtime_state": "disabled"
                if not enabled
                else "error"
                if key in self._failures
                else "loaded"
                if key in self._instances
                else "not_loaded",
                "artifacts_complete": not missing,
                "benchmark": self._benchmarks[key],
            }
            if not enabled:
                status["reason"] = "Disabled on this deployment (ENABLED_MODELS)."
            elif missing:
                status["reason"] = f"Missing artifacts: {', '.join(missing)}"
            elif key in self._failures:
                status["reason"] = self._failures[key]
            component_statuses.append(status)
        usable = [item for item in component_statuses if item["available"]]
        recommended = {
            "id": "contextsense",
            "name": "ContextSense (Recommended)",
            "enabled": bool(self.enabled),
            "available": bool(usable),
            "loaded": any(item["loaded"] for item in component_statuses),
            "runtime_state": "loaded" if any(item["loaded"] for item in component_statuses) else "not_loaded",
            "artifacts_complete": len(usable) == len(self._definitions),
            "reason": "Transparent ensemble of "
            + ", ".join(item["name"] for item in usable)
            + " with narrow short-text semantic guardrails."
            if usable
            else "No constituent model is available.",
        }
        return [recommended, *component_statuses]

    def benchmarks(self) -> list[dict]:
        entries = [
            {"model": name.upper(), **metrics, "source": f"preds/val_predictions_{name}.csv"}
            for name, metrics in self._benchmarks.items()
        ]
        return sorted(entries, key=lambda entry: entry["macro_f1"], reverse=True)
