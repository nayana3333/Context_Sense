"""Train the reproducible TF-IDF + LinearSVC baseline."""

from __future__ import annotations

import json

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

from mental_health.registry import clean_text
from mental_health.training_utils import ROOT, load_config, load_dataset, mlflow_run, set_seed


def train() -> dict:
    config = load_config()
    seed = config["random_seed"]
    set_seed(seed)
    frame = load_dataset()
    encoder = LabelEncoder().fit(config["labels"])
    labels = encoder.transform(frame["status"])
    cleaned = frame["statement"].map(clean_text)
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        cleaned,
        labels,
        test_size=config["validation_fraction"],
        random_state=seed,
        stratify=labels,
    )
    vectorizer = TfidfVectorizer(max_features=config["max_features"], ngram_range=(1, 2), sublinear_tf=True)
    train_features = vectorizer.fit_transform(train_texts)
    validation_features = vectorizer.transform(val_texts)
    model = LinearSVC(class_weight="balanced", random_state=seed)

    with mlflow_run("svm-tfidf"):
        model.fit(train_features, train_labels)
        predictions = model.predict(validation_features)
        metrics = {
            "accuracy": float(accuracy_score(val_labels, predictions)),
            "macro_f1": float(f1_score(val_labels, predictions, average="macro")),
            "weighted_f1": float(f1_score(val_labels, predictions, average="weighted")),
        }
        try:
            import mlflow

            mlflow.log_params({"max_features": config["max_features"], "ngram_range": "1,2", "seed": seed})
            mlflow.log_metrics(metrics)
        except ImportError:
            pass

    model_dir = ROOT / "results" / "SVM"
    model_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "preds").mkdir(exist_ok=True)
    joblib.dump(model, model_dir / "svm_model.joblib")
    joblib.dump(vectorizer, model_dir / "tfidf_vectorizer.joblib")
    (model_dir / "metadata.json").write_text(
        json.dumps(
            {"version": "svm-v2", "labels": encoder.classes_.tolist(), "metrics": metrics, "config": config}, indent=2
        ),
        encoding="utf-8",
    )
    import pandas as pd

    pd.DataFrame({"true_label": val_labels, "predicted_label": predictions}).to_csv(
        ROOT / "preds" / "val_predictions_svm.csv", index=False
    )
    return metrics


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
