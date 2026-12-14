"""Fit TF-IDF + logistic regression and a BiGRU on the same train rows."""
import argparse
import csv
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from router import IntentGRU, encode, tokenize, vocabulary

SEED = 42
EXPECTED_SHA256 = "6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434"


def load_rows(path):
    grouped = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            normalized = " ".join(tokenize(row["instruction"]))
            grouped[normalized].append(row)
    clean, stress, conflict, duplicates = [], [], 0, 0
    for text, matches in grouped.items():
        if not text or len({row["intent"] for row in matches}) != 1:
            conflict += len(matches)
            continue
        duplicates += len(matches) - 1
        row = matches[0]
        partition = stress if any("Z" in item["flags"] for item in matches) else clean
        partition.append({"text": text, "intent": row["intent"], "category": row["category"]})
    return clean, stress, {"raw": sum(map(len, grouped.values())), "conflict_or_empty": conflict,
                           "duplicates": duplicates}


def measure(targets, predictions, labels):
    return {"accuracy": float(accuracy_score(targets, predictions)),
            "macro_f1": float(f1_score(targets, predictions, labels=labels, average="macro", zero_division=0))}


def loader(rows, vocab, classes, batch, shuffle=False):
    class_to_id = {label: i for i, label in enumerate(classes)}
    dataset = TensorDataset(encode([r["text"] for r in rows], vocab),
                            torch.tensor([class_to_id[r["intent"]] for r in rows]))
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, generator=torch.Generator().manual_seed(SEED))


@torch.inference_mode()
def evaluate(model, batches, device):
    model.eval()
    loss, logits, labels = 0., [], []
    criterion = nn.CrossEntropyLoss(reduction="sum")
    for x, y in batches:
        prediction = model(x.to(device))
        loss += criterion(prediction, y.to(device)).item()
        logits.append(prediction.cpu())
        labels.append(y)
    scores, targets = torch.cat(logits), torch.cat(labels)
    return loss / len(targets), scores, targets


def select_threshold(scores, targets):
    confidence, predictions = scores.softmax(1).max(1)
    candidates = [i / 100 for i in range(30, 96, 5)]
    # Max coverage at >=95% validation accuracy, at least 10% of validation accepted.
    for threshold in candidates:
        mask = confidence >= threshold
        if mask.sum().item() >= math.ceil(len(targets) * .10) and (predictions[mask] == targets[mask]).float().mean().item() >= .95:
            return threshold, True
    return .95, False


def gate_stats(scores, targets, threshold):
    confidence, predictions = scores.softmax(1).max(1)
    mask = confidence >= threshold
    accepted = mask.sum().item()
    return {"accepted": accepted, "coverage": accepted / len(targets),
            "accuracy_when_accepted": (predictions[mask] == targets[mask]).sum().item() / accepted if accepted else None}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/bitext.csv"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.epochs < 1 or (args.output / "metrics.json").exists():
        parser.error("Pozitif epoch ve yeni bir çıktı klasörü kullan.")
    source_hash = hashlib.sha256(args.data.read_bytes()).hexdigest()
    if source_hash != EXPECTED_SHA256:
        parser.error("Veri arşivinin SHA-256 özeti beklenen Bitext CSV ile eşleşmiyor.")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clean, stress, audit = load_rows(args.data)
    train, remainder = train_test_split(clean, test_size=.30, stratify=[r["intent"] for r in clean], random_state=SEED)
    validation, test = train_test_split(remainder, test_size=.50, stratify=[r["intent"] for r in remainder], random_state=SEED)
    partitions = {"train": train, "validation": validation, "test": test, "typo_stress": stress}
    sets = [{r["text"] for r in rows} for rows in partitions.values()]
    assert all(not a & b for i, a in enumerate(sets) for b in sets[i+1:])
    write_json(args.output / "splits.json", {part: [hashlib.sha256(r["text"].encode()).hexdigest() for r in rows]
                                            for part, rows in partitions.items()})
    classes = sorted({r["intent"] for r in train})
    routes = {r["intent"]: r["category"] for r in train}
    for rows in partitions.values():
        assert set(r["intent"] for r in rows) <= set(classes)
    vocab = vocabulary(r["text"] for r in train)
    print(device, {k: len(v) for k, v in partitions.items()}, "vocab", len(vocab), flush=True)
    baseline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, tokenizer=str.split, token_pattern=None),
                             LogisticRegression(C=4, max_iter=500, random_state=SEED))
    start = time.perf_counter()
    baseline.fit([r["text"] for r in train], [r["intent"] for r in train])
    baseline_seconds = time.perf_counter() - start
    model = IntentGRU(len(vocab), len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
    criterion = nn.CrossEntropyLoss()
    batches = {part: loader(rows, vocab, classes, 128, shuffle=part == "train") for part, rows in partitions.items()}
    best_loss, best_epoch, history = float("inf"), 0, []
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.
        for x, y in batches["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.detach().item() * len(y)
        loss, scores, labels = evaluate(model, batches["validation"], device)
        acc = (scores.argmax(1) == labels).float().mean().item()
        history.append({"epoch": epoch, "train_loss": train_loss/len(train), "val_loss": loss, "val_accuracy": acc})
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(f"Epoch {epoch:02d} train CE={train_loss/len(train):.4f} val CE={loss:.4f} val accuracy={acc:.2%}", flush=True)
    training_seconds = time.perf_counter() - start
    model.load_state_dict(weights)
    _, val_scores, val_targets = evaluate(model, batches["validation"], device)
    threshold, threshold_target_met = select_threshold(val_scores, val_targets)
    saved = {"weights": weights, "vocab": vocab, "classes": classes, "routes": routes, "threshold": threshold,
             "best_epoch": best_epoch}
    torch.save(saved, args.output / "router.pt")
    write_json(args.output / "selection.json", {"best_epoch": best_epoch, "validation_loss": best_loss,
               "threshold": threshold, "validation_target_met": threshold_target_met, "test_seen": False,
               "checkpoint_sha256": hashlib.sha256((args.output / "router.pt").read_bytes()).hexdigest()})
    metrics = {"data": audit, "split_sizes": {k: len(v) for k, v in partitions.items()},
               "class_distribution": {k: dict(Counter(r["intent"] for r in v)) for k, v in partitions.items()},
               "history": history, "classes": classes, "routes": routes, "best_epoch": best_epoch, "threshold": threshold,
               "threshold_target_met": threshold_target_met, "params": sum(p.numel() for p in model.parameters()),
               "vocab_size": len(vocab), "seed": SEED, "torch": str(torch.__version__), "device": str(device),
               "device_name": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
               "training_seconds": training_seconds, "baseline_seconds": baseline_seconds, "dataset_sha256": source_hash}
    for name in ("validation", "test", "typo_stress"):
        rows = partitions[name]
        loss, scores, targets = evaluate(model, batches[name], device)
        actual = [r["intent"] for r in rows]
        gru_preds = [classes[i] for i in scores.argmax(1).tolist()]
        base_preds = baseline.predict([r["text"] for r in rows]).tolist()
        metrics[name] = {"gru": measure(actual, gru_preds, classes), "baseline": measure(actual, base_preds, classes),
                         "gate": gate_stats(scores, targets, threshold), "loss": loss,
                         "confusion": confusion_matrix(actual, gru_preds, labels=classes).tolist()}
        if name != "validation":
            # No dataset text is copied to the repo. Row hashes identify errors reproducibly.
            write_json(args.output / f"{name}_predictions.json", [
                {"id": hashlib.sha256(row["text"].encode()).hexdigest(), "true": row["intent"], "gru": gru, "baseline": base}
                for row, gru, base in zip(rows, gru_preds, base_preds)])
    write_json(args.output / "metrics.json", metrics)
    print({name: {k: v for k, v in metrics[name].items() if k in {"gru", "baseline", "gate"}}
           for name in ("validation", "test", "typo_stress")}, flush=True)


if __name__ == "__main__":
    main()
