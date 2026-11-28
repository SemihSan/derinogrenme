"""CIFAR-10 üzerinde 32x32 ResNet-18'i sıfırdan eğitir."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import hashlib
import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from cv_project.data import CLASSES, ImageDataset, split_indices, train_statistics
from cv_project.metrics import benchmark, classification_metrics, evaluate, synchronize
from cv_project.model import build_model, load_checkpoint
from cv_project.reporting import create_report, write_json


def seed_worker(_):
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results") / f"run_{uuid4().hex[:8]}")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Çıktı klasörü dolu; yeni --output kullanın.")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["pretrained"] or config["architecture"] != "resnet18_cifar":
        parser.error("Bu deney sıfırdan resnet18_cifar eğitir.")
    if config["epochs"] < 1 or config["batch_size"] < 1 or config["workers"] < 0:
        parser.error("Epoch/batch pozitif, workers negatif olmayan bir sayı olmalı.")
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA bulunamadı.")
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(config["cpu_threads"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    raw = CIFAR10(root=args.data_dir, train=True, download=True)
    train_idx, val_idx = split_indices(raw.targets, seed, config["validation_per_class"])
    normalization = train_statistics(raw.data, train_idx)
    training = ImageDataset(raw.data, raw.targets, train_idx, normalization, augment=True)
    training_eval = ImageDataset(raw.data, raw.targets, train_idx, normalization)
    validation = ImageDataset(raw.data, raw.targets, val_idx, normalization)
    generator = torch.Generator().manual_seed(seed)
    common = {"num_workers": config["workers"], "pin_memory": device.type == "cuda",
              "persistent_workers": config["workers"] > 0, "worker_init_fn": seed_worker}
    loader = DataLoader(training, batch_size=config["batch_size"], shuffle=True, generator=generator, **common)
    # Train ve validation metrikleri augmentasyon olmadan aynı epoch sonu ağırlıklarıyla ölçülür.
    train_eval_loader = DataLoader(training_eval, batch_size=256, **common)
    val_loader = DataLoader(validation, batch_size=256, **common)
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / "split_indices.npz", train=train_idx, validation=val_idx)
    write_json(args.output / "config.json", config)
    write_json(args.output / "normalization.json", normalization)
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    criterion = nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    checkpoint = args.output / "best.pt"
    best_loss, best_epoch, history = float("inf"), 0, []
    synchronize(device)
    start = time.perf_counter()
    print(f"Cihaz: {device}; train={len(training)}, validation={len(validation)}; epoch={config['epochs']}", flush=True)
    for epoch in range(1, config["epochs"] + 1):
        epoch_start = time.perf_counter()
        model.train()
        lr = optimizer.param_groups[0]["lr"]
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        train_metrics = evaluate(model, train_eval_loader, device)
        val_metrics = evaluate(model, val_loader, device)
        scheduler.step()
        row = {"epoch": epoch, "learning_rate": lr, "train_loss": train_metrics["loss"],
               "train_accuracy": train_metrics["accuracy"], "validation_loss": val_metrics["loss"],
               "validation_accuracy": val_metrics["accuracy"]}
        if val_metrics["loss"] < best_loss:
            best_loss, best_epoch = val_metrics["loss"], epoch
            torch.save({"architecture": "resnet18_cifar", "state_dict": model.state_dict(), "config": config,
                        "normalization": normalization, "classes": CLASSES, "best_epoch": epoch}, checkpoint)
        synchronize(device)
        row["epoch_seconds"] = time.perf_counter() - epoch_start
        history.append(row)
        write_json(args.output / "history.json", history)
        print(f"Epoch {epoch:02d}/{config['epochs']} train_loss={row['train_loss']:.4f} "
              f"val_loss={row['validation_loss']:.4f} train_acc={row['train_accuracy']:.2%} "
              f"val_acc={row['validation_accuracy']:.2%} time={row['epoch_seconds']:.1f}s", flush=True)
    synchronize(device)
    training_seconds = time.perf_counter() - start
    # Son testten önce model/epoch seçimini sabitle.
    write_json(args.output / "selection.json", {"criterion": config["selection_criterion"], "best_epoch": best_epoch,
               "validation_loss": best_loss, "test_evaluated_at_selection": False,
               "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()})
    model, _ = load_checkpoint(checkpoint, device)
    test_raw = CIFAR10(root=args.data_dir, train=False, download=True)
    test = ImageDataset(test_raw.data, test_raw.targets, np.arange(len(test_raw)), normalization)
    test_loader = DataLoader(test, batch_size=256, **common)
    final = evaluate(model, test_loader, device)
    metrics = classification_metrics(final["targets"], final["predictions"])
    metrics["loss"] = final["loss"]
    sample = test[0][0].unsqueeze(0)
    timing = {"training_device": benchmark(model, sample, device)}
    if device.type != "cpu":
        model = model.cpu()
    timing["deployment_cpu"] = benchmark(model, sample, "cpu")
    predictions = [{"test_index": i, "true": t, "predicted": p}
                   for i, (t, p) in enumerate(zip(final["targets"], final["predictions"]))]
    write_json(args.output / "test_predictions.json", predictions)
    metadata = {"date_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
                "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
                "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                "device": str(device), "processor": platform.processor(), "cpu_threads": config["cpu_threads"],
                "train_count": len(training), "validation_count": len(validation), "test_count": len(test),
                "parameter_count": sum(p.numel() for p in model.parameters()), "training_seconds": training_seconds,
                "best_epoch": best_epoch, "normalization": normalization,
                "source_hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                  [Path("train.py"), *sorted(Path("cv_project").glob("*.py"))]}}
    results = {"config": config, "metadata": metadata, "history": history, "test": metrics, "inference": timing}
    write_json(args.output / "results.json", results)
    with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    create_report(args.output, results, test_raw.data, predictions)
    print(f"SON TEST: accuracy={metrics['accuracy']:.2%}; macro_F1={metrics['macro_f1']:.4f}; best_epoch={best_epoch}", flush=True)
    print(f"Rapor: {args.output / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
