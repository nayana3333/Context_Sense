"""Fine-tune BERT and save a complete local inference bundle."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from mental_health.training_utils import ROOT, encode_labels, load_config, load_dataset, set_seed, split_corrected


class EncodedDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {key: self.encodings[key][index] for key in self.encodings}
        item["labels"] = int(self.labels[index])
        return item


def train() -> dict:
    config = load_config()
    seed = config["random_seed"]
    set_seed(seed)
    frame = load_dataset()
    label_names = sorted(config["labels"])
    labels = pd.Series(encode_labels(frame["status"], config["labels"]), index=frame.index)
    # Same split as svm.py and lstm.py, so all three models are held out on identical rows.
    train_ids, val_ids = split_corrected(frame, config)
    train_texts, val_texts = frame["statement"].loc[train_ids], frame["statement"].loc[val_ids]
    train_labels, val_labels = labels.loc[train_ids].to_numpy(), labels.loc[val_ids].to_numpy()
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    # Pad per batch (DataCollatorWithPadding), not to the dataset-wide maximum: much faster on CPU/GPU.
    train_encodings = tokenizer(train_texts.tolist(), truncation=True, max_length=config["max_sequence_length"])
    val_encodings = tokenizer(val_texts.tolist(), truncation=True, max_length=config["max_sequence_length"])
    train_data = EncodedDataset(train_encodings, train_labels)
    validation_data = EncodedDataset(val_encodings, val_labels)
    id2label = dict(enumerate(label_names))
    model = AutoModelForSequenceClassification.from_pretrained(
        "bert-base-uncased",
        num_labels=len(label_names),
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
        data_collator=DataCollatorWithPadding(tokenizer),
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
            {"version": "bert-v2", "metrics": metrics, "seed": seed, "labels": label_names}, indent=2
        ),
        encoding="utf-8",
    )
    pd.DataFrame({"row_id": val_ids, "true_label": val_labels, "predicted_label": predictions}).to_csv(
        ROOT / "preds" / "val_predictions_bert.csv", index=False
    )
    return metrics


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
