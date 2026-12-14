"""Build submission figures and run the live-demo examples on the saved model."""
import hashlib
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from router import classify, load_router

ROOT = Path("results")


def get(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def main():
    torch.set_num_threads(4)
    metrics, selection, splits = get("metrics.json"), get("selection.json"), get("splits.json")
    bins = [set(rows) for rows in splits.values()]
    assert sum(map(len, bins)) == len(set.union(*bins))
    assert min(metrics["history"], key=lambda row: row["val_loss"])["epoch"] == selection["best_epoch"]
    assert hashlib.sha256((ROOT / "router.pt").read_bytes()).hexdigest() == selection["checkpoint_sha256"]
    model, saved = load_router(ROOT / "router.pt")
    sample = "Can I pay with a debit card?"
    for _ in range(10):
        classify(model, saved, sample)
    times = []
    for _ in range(100):
        start = time.perf_counter()
        classify(model, saved, sample)
        times.append((time.perf_counter() - start) * 1000)
    cases = json.loads(Path("demo_cases.json").read_text(encoding="utf-8"))
    demo = [{**case, **classify(model, saved, case["message"])} for case in cases]
    errors = {}
    for split in ("test", "typo_stress"):
        records = get(f"{split}_predictions.json")
        assert {r["id"] for r in records} == set(splits[split])
        for method in ("gru", "baseline"):
            correct = sum(r["true"] == r[method] for r in records)
            assert correct / len(records) == metrics[split][method]["accuracy"]
        pairs = Counter((r["true"], r["gru"]) for r in records if r["true"] != r["gru"])
        errors[split] = [{"true": true, "prediction": pred, "count": count}
                         for (true, pred), count in pairs.most_common(8)]
    summary = {"demo": demo, "errors": errors, "cpu_latency_ms": statistics.median(times),
               "cpu_latency_repeats": 100, "same_checkpoint": True, "split_overlap": 0}
    (ROOT / "analysis.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    navy, teal, gray = "#12304A", "#06766C", "#62788A"
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    h = metrics["history"]
    for key, label, color in [("train_loss", "Eğitim", navy), ("val_loss", "Doğrulama", teal)]:
        axes[0].plot([r["epoch"] for r in h], [r[key] for r in h], label=label, marker="o", color=color)
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy (log ölçek)", yscale="log")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=.2)
    categories = ["Ana test", "Yazım hatası"]
    for method, shift, label, color in [("baseline", -.18, "TF-IDF + LR", gray), ("gru", .18, "BiGRU", teal)]:
        values = [metrics[name][method]["macro_f1"] * 100 for name in ("test", "typo_stress")]
        bars = axes[1].bar([n + shift for n in range(2)], values, width=.34, label=label, color=color)
        axes[1].bar_label(bars, labels=[f"{v:.2f}".replace(".", ",") for v in values], padding=3)
    axes[1].set(xticks=[0, 1], xticklabels=categories, ylim=(0, 110), ylabel="Macro F1 × 100")
    axes[1].legend(frameon=False, loc="lower right")
    figure.savefig(ROOT / "learning_and_results.png", dpi=150)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
