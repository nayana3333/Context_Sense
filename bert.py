"""Fine-tune BERT and save a complete local inference bundle."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

from mental_health.training_utils import ROOT, load_config, load_dataset, set_seed


class EncodedDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {key: torch.tensor(value[index]) for key, value in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[index])
        return item


def train() -> dict:
    config = load_config()
    seed = config["random_seed"]
    set_seed(seed)
    frame = load_dataset()
    encoder = LabelEncoder().fit(config["labels"])
    labels = encoder.transform(frame["status"])
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        frame["statement"], labels, test_size=config["validation_fraction"], random_state=seed, stratify=labels
    )
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    train_encodings = tokenizer(
        train_texts.tolist(), truncation=True, padding=True, max_length=config["max_sequence_length"]
    )
    val_encodings = tokenizer(
        val_texts.tolist(), truncation=True, padding=True, max_length=config["max_sequence_length"]
    )
    train_data = EncodedDataset(train_encodings, train_labels)
    validation_data = EncodedDataset(val_encodings, val_labels)
    id2label = {index: label for index, label in enumerate(encoder.classes_)}
    model = AutoModelForSequenceClassification.from_pretrained(
        "bert-base-uncased",
        num_labels=len(encoder.classes_),
        id2label=id2label,
        label2id={label: index for index, label in id2label.items()},
    )

    def compute_metrics(output):
        predictions = np.argmax(output.predictions, axis=1)
        return {
            "accuracy": accuracy_score(output.label_ids, predictions),
            "macro_f1": f1_score(output.label_ids, predictions, average="macro"),
        }

    model_dir = ROOT / "results" / "BERT"
    epochs = int(os.getenv("EPOCHS", "2"))
    arguments = TrainingArguments(
        output_dir=str(ROOT / "training_output" / "bert"),
        num_train_epochs=epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to=[],
        seed=seed,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_data,
        eval_dataset=validation_data,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    prediction_output = trainer.predict(validation_data)
    predictions = prediction_output.predictions.argmax(axis=1)
    metrics = compute_metrics(prediction_output)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    (model_dir / "metadata.json").write_text(
        json.dumps(
            {"version": "bert-v2", "metrics": metrics, "seed": seed, "labels": encoder.classes_.tolist()}, indent=2
        ),
        encoding="utf-8",
    )
    pd.DataFrame({"true_label": val_labels, "predicted_label": predictions}).to_csv(
        ROOT / "preds" / "val_predictions_bert.csv", index=False
    )
    return metrics


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
