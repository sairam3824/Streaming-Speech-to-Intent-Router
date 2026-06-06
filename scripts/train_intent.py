#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


def read_jsonl(path: Path) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            texts.append(row["text"])
            labels.append(row["intent"])
    if not texts:
        raise ValueError(f"No rows in {path}")
    return texts, labels


def train_sklearn(args) -> dict:
    from sentence_transformers import SentenceTransformer

    texts, labels = read_jsonl(Path(args.data))
    label_names = sorted(set(labels))
    y = np.array([label_names.index(label) for label in labels])
    train_texts, test_texts, y_train, y_test = train_test_split(
        texts,
        y,
        test_size=0.2,
        random_state=7,
        stratify=y,
    )
    embedder = SentenceTransformer(args.embedding_model)
    x_train = embedder.encode(train_texts, normalize_embeddings=True, show_progress_bar=True)
    x_test = embedder.encode(test_texts, normalize_embeddings=True, show_progress_bar=True)

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    print(classification_report(y_test, predictions, target_names=label_names))

    latency_texts = test_texts[: min(100, len(test_texts))]
    started = time.perf_counter()
    latency_embeddings = embedder.encode(latency_texts, normalize_embeddings=True)
    model.predict_proba(latency_embeddings)
    latency_ms = ((time.perf_counter() - started) / len(latency_texts)) * 1000

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "intent_logreg.joblib"
    labels_path = output_dir / "intent_labels.json"
    joblib.dump(model, model_path)
    labels_path.write_text(json.dumps(label_names, indent=2), encoding="utf-8")

    print(f"sklearn+bge accuracy={accuracy:.4f} avg_latency={latency_ms:.2f}ms")
    print(f"wrote {model_path} and {labels_path}")
    return {"accuracy": accuracy, "latency_ms": latency_ms, "model_path": str(model_path)}


def export_onnx_if_requested(args) -> None:
    if not args.export_onnx:
        return
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
    except ImportError:
        print("skipping ONNX export; install with .[export]")
        return
    model_path = Path(args.output_dir) / "intent_logreg.joblib"
    onnx_path = Path(args.output_dir) / "intent_logreg.onnx"
    model = joblib.load(model_path)
    initial_type = [("embedding", FloatTensorType([None, 384]))]
    onnx_model = convert_sklearn(model, initial_types=initial_type)
    onnx_path.write_bytes(onnx_model.SerializeToString())
    print(f"wrote {onnx_path}")


def try_distilbert(args) -> dict[str, Any] | None:
    try:
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError:
        print("skipping DistilBERT; install with .[distilbert]")
        return None

    texts, labels = read_jsonl(Path(args.data))
    label_names = sorted(set(labels))
    label_to_id = {label: index for index, label in enumerate(label_names)}
    y = [label_to_id[label] for label in labels]
    train_texts, test_texts, y_train, y_test = train_test_split(
        texts,
        y,
        test_size=0.2,
        random_state=7,
        stratify=y,
    )

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    class IntentDataset(torch.utils.data.Dataset):
        def __init__(self, rows: list[str], row_labels: list[int]):
            self.encodings = tokenizer(rows, truncation=True, padding=True, max_length=48)
            self.labels = row_labels

        def __getitem__(self, idx: int) -> dict[str, Any]:
            item = {key: torch.tensor(value[idx]) for key, value in self.encodings.items()}
            item["labels"] = torch.tensor(self.labels[idx])
            return item

        def __len__(self) -> int:
            return len(self.labels)

    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=len(label_names),
        id2label={index: label for label, index in label_to_id.items()},
        label2id=label_to_id,
    )
    training_args = TrainingArguments(
        output_dir=str(Path(args.output_dir) / "distilbert_runs"),
        learning_rate=3e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=4,
        logging_steps=20,
        save_strategy="no",
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=IntentDataset(train_texts, y_train),
        eval_dataset=IntentDataset(test_texts, y_test),
    )
    trainer.train()

    predictions = trainer.predict(IntentDataset(test_texts, y_test))
    predicted_labels = np.argmax(predictions.predictions, axis=1)
    accuracy = accuracy_score(y_test, predicted_labels)
    print(classification_report(y_test, predicted_labels, target_names=label_names))

    latency_texts = test_texts[: min(100, len(test_texts))]
    started = time.perf_counter()
    with torch.no_grad():
        inputs = tokenizer(latency_texts, truncation=True, padding=True, max_length=48, return_tensors="pt")
        model(**inputs)
    latency_ms = ((time.perf_counter() - started) / len(latency_texts)) * 1000

    output_dir = Path(args.output_dir) / "distilbert_intent"
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    (output_dir / "intent_labels.json").write_text(json.dumps(label_names, indent=2), encoding="utf-8")
    print(f"distilbert accuracy={accuracy:.4f} avg_latency={latency_ms:.2f}ms")
    print(f"wrote {output_dir}")
    return {"accuracy": accuracy, "latency_ms": latency_ms, "model_path": str(output_dir)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/intents.jsonl")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument(
        "--try-distilbert",
        action="store_true",
        help="Fine-tune and benchmark DistilBERT as a slower baseline candidate.",
    )
    args = parser.parse_args()

    result = train_sklearn(args)
    distilbert_result = None
    if args.try_distilbert:
        distilbert_result = try_distilbert(args)
    if result["accuracy"] < 0.95:
        raise SystemExit("Accuracy below 95%; add more paraphrases or inspect intent overlap.")
    if distilbert_result and distilbert_result["accuracy"] >= 0.95:
        winner = min([result, distilbert_result], key=lambda item: item["latency_ms"])
        print(f"selected lower-latency >95% model: {winner['model_path']}")
    else:
        print("selected sklearn+bge model")
    export_onnx_if_requested(args)


if __name__ == "__main__":
    main()
