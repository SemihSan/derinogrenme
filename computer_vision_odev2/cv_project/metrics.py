import time

import numpy as np
import torch
from torch import nn


def classification_metrics(targets, predictions, num_classes=10):
    targets, predictions = np.asarray(targets, dtype=int), np.asarray(predictions, dtype=int)
    if targets.size == 0 or targets.shape != predictions.shape:
        raise ValueError("Etiket ve tahmin dizileri boş olmamalı ve aynı boyutta olmalı.")
    if np.any(targets < 0) or np.any(targets >= num_classes) or np.any(predictions < 0) or np.any(predictions >= num_classes):
        raise ValueError("Sınıf indeksleri geçerli aralıkta olmalı.")
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(matrix, (targets, predictions), 1)
    tp = np.diag(matrix).astype(float)
    support, predicted_support = matrix.sum(1), matrix.sum(0)
    precision = np.divide(tp, predicted_support, out=np.zeros_like(tp), where=predicted_support > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    return {"accuracy": float(tp.sum() / targets.size),
            "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
            "macro_f1": float(f1.mean()), "weighted_f1": float(np.average(f1, weights=support)),
            "confusion_matrix": matrix.tolist(),
            "per_class": [{"class_index": i, "precision": float(precision[i]), "recall": float(recall[i]),
                           "f1": float(f1[i]), "support": int(support[i])} for i in range(num_classes)]}


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss, count, targets, predictions = 0.0, 0, [], []
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        logits = model(images)
        loss += criterion(logits, labels).item()
        count += labels.size(0)
        predictions.extend(logits.argmax(1).cpu().tolist())
        targets.extend(labels.cpu().tolist())
    if not count:
        raise ValueError("Boş veri kümesi değerlendirilemez.")
    return {"loss": loss / count, "accuracy": float(np.mean(np.array(targets) == np.array(predictions))),
            "targets": targets, "predictions": predictions}


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def benchmark(model, sample, device, warmup=10, repeats=100):
    model.eval()
    sample = sample.to(device)
    for _ in range(warmup):
        model(sample)
    synchronize(device)
    times = []
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        model(sample)
        synchronize(device)
        times.append((time.perf_counter() - start) * 1000)
    return {"device": str(device), "batch_size": int(sample.shape[0]), "warmup": warmup, "repeats": repeats,
            "mean_ms": float(np.mean(times)), "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "scope": "Yalnızca forward; veri zaten cihazda. Model yükleme, dosya okuma, resize, transfer, UI ve ağ hariç."}
