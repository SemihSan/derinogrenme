"""Öğrencinin telefonla çektiği tam 5 görüntüyü gerçek etiketleriyle değerlendirir."""
import argparse
import csv
import hashlib
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageOps

from cv_project.data import CLASSES
from cv_project.inference import Predictor
from cv_project.reporting import write_json


def read_photo_labels(csv_path):
    csv_path = Path(csv_path).resolve()
    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["file", "label"]:
            raise ValueError("CSV başlığı file,label olmalı.")
        rows = list(reader)
    if len(rows) != 5:
        raise ValueError(f"Ödev tam 5 farklı telefon fotoğrafı istiyor; CSV içinde {len(rows)} satır var.")
    names, digests = set(), set()
    for row in rows:
        if row["label"] not in CLASSES:
            raise ValueError(f"Geçersiz sınıf: {row['label']}. Geçerli: {', '.join(CLASSES)}")
        path = (csv_path.parent / row["file"]).resolve()
        if not path.is_relative_to(csv_path.parent) or not path.is_file():
            raise ValueError(f"Fotoğraf bulunamadı veya fotoğraf klasörü dışında: {row['file']}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path in names or digest in digests:
            raise ValueError("Beş farklı dosya/görüntü gerekli; tekrarlanan fotoğraf var.")
        names.add(path)
        digests.add(digest)
        row["path"], row["sha256"] = path, digest
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=Path("real_photos/labels.csv"))
    parser.add_argument("--checkpoint", type=Path, default=Path("results/main/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/real_photos"))
    args = parser.parse_args()
    try:
        rows = read_photo_labels(args.labels)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Sonuç klasörü dolu; yeni --output seçin.")
    torch.set_num_threads(4)
    predictor = Predictor(args.checkpoint)
    predictor.predict(Image.new("RGB", (32, 32), "gray"))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "processed").mkdir()
    records = []
    figure, axes = plt.subplots(2, 5, figsize=(15, 7))
    for i, row in enumerate(rows):
        with Image.open(row["path"]) as image:
            original = ImageOps.exif_transpose(image).convert("RGB")
        result = predictor.predict(original)
        result["input_preview"].save(args.output / "processed" / f"{i+1:02d}.png")
        record = {"file": row["file"], "sha256": row["sha256"], "true": row["label"],
                  "predicted": result["prediction"], "correct": row["label"] == result["prediction"],
                  "top3": result["top3"], "pipeline_ms": result["pipeline_ms"]}
        records.append(record)
        axes[0, i].imshow(original)
        axes[0, i].set_title(f"Photo {i+1}\nTrue: {row['label']}")
        axes[1, i].imshow(result["input_preview"])
        axes[1, i].set_title(f"Pred: {result['prediction']}\nScore: {result['top3'][0]['score']:.1%}",
                             color="green" if record["correct"] else "red")
        axes[0, i].axis("off")
        axes[1, i].axis("off")
    figure.suptitle("Student phone photographs / 32x32 model inputs")
    figure.tight_layout()
    figure.savefig(args.output / "photo_predictions.png", dpi=150)
    plt.close(figure)
    correct = sum(r["correct"] for r in records)
    write_json(args.output / "predictions.json", {"records": records, "count": 5, "correct": correct,
               "accuracy": correct / 5, "checkpoint": str(args.checkpoint),
               "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()})
    lines = ["# Telefonla çekilen 5 gerçek fotoğraf", "", f"**Doğru tahmin: {correct}/5 — accuracy: {correct/5:.2%}.**", "",
             "Fotoğraflar kullanıcı tarafından çekilen görüntüler olarak sağlandı; kaynak dosya özetleri predictions.json içindedir. "
             "Bu değerlendirme önceden seçilen checkpoint ile yapılmıştır. Başarı yükseltmek için bu görüntüler üzerinde model seçilmez.", "",
             "| Fotoğraf | Gerçek | Tahmin | Doğru | Skor | İşlem (ms) |", "|---|---|---|---|---:|---:|"]
    lines.extend(f"| {r['file']} | {r['true']} | {r['predicted']} | {'Evet' if r['correct'] else 'Hayır'} | "
                 f"{r['top3'][0]['score']:.2%} | {r['pipeline_ms']:.2f} |" for r in records)
    lines.extend(["", "![Gerçek fotoğraflar ve model çıktıları](photo_predictions.png)", "",
                  "## Yorum", "", "Yeşil tahminler başarılı, kırmızı tahminler başarısız örneklerdir. "
                  "Başarılı ve hatalı örneklerde nesnenin kapladığı alan, arka plan, ışık, bulanıklık ve 32×32 görüntüde kalan ayrıntıları karşılaştırın. "
                  "Yüksek softmax skoru doğru tahmin garantisi değildir. Beş fotoğraf genel gerçek dünya performansını tahmin etmek için yeterli değildir; "
                  "test accuracy ile bu küçük kişisel grubun accuracy'si eşdeğer ölçümler değildir.", ""])
    (args.output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Gerçek fotoğraf accuracy: {correct}/5 = {correct/5:.2%}. Rapor: {args.output / 'REPORT.md'}")


if __name__ == "__main__":
    main()
