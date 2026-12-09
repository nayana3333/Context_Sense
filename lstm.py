"""Train a reproducible LSTM and save a complete inference bundle."""

from __future__ import annotations

import json
import os
import re
from collections import Counter

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from mental_health.training_utils import (
    ROOT,
    encode_labels,
    load_config,
    load_dataset,
    mlflow_run,
    set_seed,
    split_corrected,
)


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_length):
        self.sequences = [
            torch.tensor([vocab.get(token, 1) for token in tokenize(text)][:max_length] or [1]) for text in texts
        ]
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.sequences[index], self.labels[index]


def collate(batch):
    sequences, labels = zip(*batch, strict=False)
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    return pad_sequence(sequences, batch_first=True, padding_value=0), lengths, torch.stack(labels)


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, output_dim: int, embed_dim: int = 128, hidden_dim: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, inputs, lengths):
        """`lengths` (true, pre-padding token counts) matter: nn.LSTM has no
        notion of padding on its own, so without packing, hidden[-1] is the
        state after also running the trailing pad-zero steps -- fine for the
        longest sequence in a batch, wrong for every shorter one. Packing
        makes the final hidden state batch-composition-independent, so a
        statement scores the same whether it's classified alone (the real
        API path) or grouped with others (training/bulk evaluation).
        """
        embedded = self.embedding(inputs)
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.fc(hidden[-1])


def train() -> dict:
    config = load_config()
    seed = config["random_seed"]
    set_seed(seed)
    frame = load_dataset()
    label_names = sorted(config["labels"])
    labels = pd.Series(encode_labels(frame["status"], config["labels"]), index=frame.index)
    train_ids, val_ids = split_corrected(frame, config)
    train_texts, val_texts = frame["statement"].loc[train_ids], frame["statement"].loc[val_ids]
    train_labels, val_labels = labels.loc[train_ids].to_numpy(), labels.loc[val_ids].to_numpy()

    counter = Counter(token for text in train_texts for token in tokenize(text))
    vocab = {word: index + 2 for index, (word, _) in enumerate(counter.most_common(config["max_features"]))}
    vocab.update({"<PAD>": 0, "<UNK>": 1})
    max_length = 256
    train_data = TextDataset(train_texts, train_labels, vocab, max_length)
    validation_data = TextDataset(val_texts, val_labels, vocab, max_length)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True, collate_fn=collate, generator=generator)
    validation_loader = DataLoader(validation_data, batch_size=64, collate_fn=collate)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMClassifier(len(vocab), len(label_names)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    epochs = int(os.getenv("EPOCHS", "20"))

    with mlflow_run("lstm"):
        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            for inputs, lengths, targets in train_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(inputs, lengths), targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"epoch={epoch + 1}/{epochs} loss={total_loss / len(train_loader):.4f}")

    model.eval()
    predictions = []
    with torch.inference_mode():
        for inputs, lengths, _targets in validation_loader:
            predictions.extend(model(inputs.to(device), lengths).argmax(dim=1).cpu().tolist())
    metrics = {
        "accuracy": float(accuracy_score(val_labels, predictions)),
        "macro_f1": float(f1_score(val_labels, predictions, average="macro")),
    }
    model_dir = ROOT / "results" / "LSTM"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "lstm_model.pt")
    (model_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "version": "lstm-v2",
                "vocab_size": len(vocab),
                "embed_dim": 128,
                "hidden_dim": 128,
                "output_dim": len(label_names),
                "max_length": max_length,
                "labels": label_names,
                "metrics": metrics,
                "seed": seed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    pd.DataFrame({"row_id": val_ids, "true_label": val_labels, "predicted_label": predictions}).to_csv(
        ROOT / "preds" / "val_predictions_lstm.csv", index=False
    )
    return metrics


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
