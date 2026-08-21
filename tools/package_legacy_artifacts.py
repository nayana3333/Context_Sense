"""Complete legacy training bundles that omitted inference-time preprocessing files."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_lstm_bundle() -> None:
    counter: Counter[str] = Counter()
    labels: set[str] = set()
    with (ROOT / "data.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            labels.add(row["status"])
            counter.update(re.findall(r"\b\w+\b", str(row.get("statement", "")).lower()))

    vocab = {word: index + 2 for index, (word, _) in enumerate(counter.most_common(10_000))}
    vocab["<PAD>"] = 0
    vocab["<UNK>"] = 1
    output_dir = ROOT / "results" / "LSTM"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    config = {
        "architecture": "LSTMClassifier",
        "vocab_size": len(vocab),
        "embed_dim": 128,
        "hidden_dim": 128,
        "output_dim": len(labels),
        "labels": sorted(labels),
        "tokenization": "lowercase regex word tokens",
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Packaged LSTM vocabulary ({len(vocab):,} tokens).")


def build_bert_tokenizer() -> None:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Install transformers before requesting --bert-tokenizer.") from exc
    output_dir = ROOT / "results" / "BERT"
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    tokenizer.save_pretrained(output_dir)
    print(f"Saved BERT tokenizer to {output_dir}.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bert-tokenizer", action="store_true", help="Download and package bert-base-uncased tokenizer"
    )
    args = parser.parse_args()
    build_lstm_bundle()
    if args.bert_tokenizer:
        build_bert_tokenizer()


if __name__ == "__main__":
    main()
