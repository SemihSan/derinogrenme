import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import CLASSES


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def create_report(output, results, test_images=None, predictions=None):
    output = Path(output)
    config, meta, metrics = results["config"], results["metadata"], results["test"]
    history = results["history"]
    best = history[meta["best_epoch"] - 1]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, metric in zip(axes, ["loss", "accuracy"]):
        for split in ["train", "validation"]:
            axis.plot([h["epoch"] for h in history], [h[f"{split}_{metric}"] for h in history], label=split)
        axis.axvline(meta["best_epoch"], color="gray", linestyle=":", label="Best validation epoch")
        axis.set(xlabel="Epoch", ylabel=metric, title=f"ResNet-18 - {metric}")
        axis.legend()
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output / "learning_curves.png", dpi=150)
    plt.close(figure)
    matrix = np.asarray(metrics["confusion_matrix"])
    figure, axis = plt.subplots(figsize=(9, 8))
    view = axis.imshow(matrix, cmap="Blues")
    for row in range(10):
        for col in range(10):
            axis.text(col, row, str(matrix[row, col]), ha="center", va="center", fontsize=7,
                      color="white" if matrix[row, col] > matrix.max() / 2 else "black")
    axis.set(xticks=range(10), yticks=range(10), xticklabels=CLASSES, yticklabels=CLASSES,
             xlabel="Predicted", ylabel="True", title="ResNet-18 - CIFAR-10 held-out test")
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right")
    figure.colorbar(view, ax=axis)
    figure.tight_layout()
    figure.savefig(output / "confusion_matrix.png", dpi=150)
    plt.close(figure)
    np.savetxt(output / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")
    class_rows = [{"class": CLASSES[row["class_index"]], **row} for row in metrics["per_class"]]
    with (output / "class_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(class_rows[0]))
        writer.writeheader()
        writer.writerows(class_rows)
    if test_images is not None and predictions is not None:
        # Test kümesinden indeks sırasına göre ilk 12 doğru ve ilk 12 yanlış; elle başarı seçilmez.
        correct = [p for p in predictions if p["true"] == p["predicted"]][:12]
        incorrect = [p for p in predictions if p["true"] != p["predicted"]][:12]
        shown = correct + incorrect
        figure, axes = plt.subplots(4, 6, figsize=(12, 8))
        for axis, row in zip(axes.flat, shown):
            axis.imshow(test_images[row["test_index"]])
            axis.set_title(f"#{row['test_index']} True: {CLASSES[row['true']]}\nPred: {CLASSES[row['predicted']]}", fontsize=8)
        for axis in axes.flat:
            axis.axis("off")
        figure.suptitle("First 12 correct / first 12 incorrect test predictions")
        figure.tight_layout()
        figure.savefig(output / "test_examples.png", dpi=150)
        plt.close(figure)
    cpu = results["inference"]["deployment_cpu"]
    trained = results["inference"]["training_device"]
    lines = ["# Computer Vision Ödev 2 — Proje Raporu", "", "**Semih — 24120205084**", "",
             "Bu rapordaki sayısal değerler tamamlanmış eğitim ve son test ölçümlerinden oluşturulmuştur.", "",
             "## İstenen proje şablonu", "", "| Alan | Öğrenci yanıtı |", "|---|---|",
             f"| Project Title | {config['project_title']} |",
             "| Problem / Task | Tek görüntüdeki baskın nesneyi 10 sınıftan birine atama; görüntü sınıflandırma |",
             "| Dataset | CIFAR-10: 60.000 renkli 32×32 görüntü, 10 sınıf; 45.000 train / 5.000 validation / 10.000 test |",
             "| Dataset URL | https://www.cs.toronto.edu/~kriz/cifar.html |",
             "| Model Architecture | CIFAR'a uyarlanmış ResNet-18, 3×3 stride-1 ilk konvolüsyon, başlangıç maxpool kaldırıldı, FC(10); weights=None |",
             "| Input Size | 3×32×32 RGB |",
             f"| Hyperparameters | LR={config['learning_rate']}; batch={config['batch_size']}; epoch={config['epochs']}; weight decay={config['weight_decay']}; label smoothing={config['label_smoothing']}; seed={config['seed']}; cosine LR scheduler |",
             "| Optimizer | AdamW; weight decay ile düzenleme ve adaptif gradyan adımları |",
             "| Activation / Output Function | Hidden: ReLU, residual bağlantılar ve BatchNorm; çıkış: 10 logits; yalnızca tahmin skorları için softmax |",
             "| Loss Function | Eğitim: CrossEntropyLoss(label_smoothing=0.05); raporlanan train/val/test loss: smoothing olmadan CrossEntropyLoss |",
             "| Evaluation Metrics | Accuracy; sınıf bazında Precision/Recall/F1; macro Precision/Recall/F1; weighted F1; confusion matrix |",
             f"| Training Environment | Python {meta['python']}; PyTorch {meta['torch']}; torchvision {meta['torchvision']}; CUDA {meta['cuda_runtime']}; {meta['gpu'] or meta['processor']} |",
             f"| Best Performance | Epoch {meta['best_epoch']}: validation accuracy {best['validation_accuracy']:.2%}; validation loss {best['validation_loss']:.4f}; son test accuracy {metrics['accuracy']:.2%}, macro F1 {metrics['macro_f1']:.4f} |",
             f"| Inference Time | Batch=1 forward: eğitim cihazı median {trained['median_ms']:.3f} ms, p95 {trained['p95_ms']:.3f} ms; uygulama CPU median {cpu['median_ms']:.3f} ms, p95 {cpu['p95_ms']:.3f} ms |",
             "| Deployment Technology | Gradio; yerel web uygulaması, RGB görüntü girişi, top-3 sınıf skorları, 32×32 giriş ön izlemesi ve işlem süresi |",
             f"| Repository | {config['repository']} |", "", "## Veri ve eğitim protokolü", "",
             "Resmî 50.000 eğitim görüntüsünden her sınıftan sabit seed ile 500 örnek validation'a ayrıldı. "
             "Test kümesinin 10.000 örneği eğitim ve seçimde kullanılmadı. Ayrım indeksleri split_indices.npz içindedir. "
             "Normalizasyon mean/std yalnızca 45.000 train örneğinden kanal bazında hesaplandı. "
             "Augmentation yalnızca eğitim batch'lerinde RandomCrop(32,padding=4) ve p=0.5 yatay çevirme içerir.", "",
             f"Normalizasyon: mean={meta['normalization']['mean']}, std={meta['normalization']['std']}.", "",
             f"Model {meta['parameter_count']:,} öğrenilebilir parametre içerir. Rastgele ağırlıklarla sıfırdan eğitildi; "
             "ImageNet veya başka bir hazır model ağırlığı kullanılmadı. ResNet'in residual bağlantıları, "
             "daha derin ağda gradyan akışını kolaylaştırır. 32×32 görüntülerde ilk 7×7 stride-2 stem ve maxpool yerine "
             "küçük görüntü ayrıntılarını koruyan 3×3 stride-1 stem kullanıldı.", "",
             "Checkpoint yalnızca minimum validation loss ile seçildi; tüm epoch'lar tamamlandı, early stopping uygulanmadı. "
             "selection.json test ölçülmeden önce epoch'u ve ağırlık SHA-256 özetini sabitler. Test sonuçlarıyla ayar yapılmadı. "
             "Train ve validation eğrileri aynı epoch sonu ağırlıklarıyla, augmentation olmadan eval modunda ölçülür. "
             "Tek seed ile yapılan çalışma istatistiksel üstünlük kanıtı değildir; farklı sürüm/donanım birebir aynı sonucu garanti etmez.", "",
             "## Ölçülen performans", "", "| Metrik | Sonuç |", "|---|---:|",
             f"| Seçilen epoch train loss | {best['train_loss']:.4f} |",
             f"| Seçilen epoch validation loss | {best['validation_loss']:.4f} |",
             f"| Seçilen epoch train accuracy | {best['train_accuracy']:.2%} |",
             f"| Seçilen epoch validation accuracy | {best['validation_accuracy']:.2%} |",
             f"| Test loss | {metrics['loss']:.4f} |", f"| Test accuracy | {metrics['accuracy']:.2%} |",
             f"| Macro precision | {metrics['macro_precision']:.4f} |", f"| Macro recall | {metrics['macro_recall']:.4f} |",
             f"| Macro F1 | {metrics['macro_f1']:.4f} |", f"| Weighted F1 | {metrics['weighted_f1']:.4f} |",
             f"| Eğitim süresi | {meta['training_seconds']:.2f} saniye ({meta['training_seconds']/60:.2f} dakika) |", "",
             "Eğitim süresi optimizer adımlarını, her epoch tam train/validation ölçümünü ve checkpoint yazımını içerir; "
             "veri indirme, kurulum, son test, grafik ve tahmin benchmark'ı hariçtir. "
             f"Tahmin benchmark'ı {cpu['warmup']} ısınma adımı ve {cpu['repeats']} tekrar ile batch=1 ölçer. "
             "CUDA zamanlamasında senkronizasyon uygulanır. Forward ölçümü model yükleme, dosya okuma, "
             "resize, cihaz transferi ve tarayıcı/ağ gecikmesini içermez. Uygulamanın gösterdiği süre ise "
             "ısınmış modelle RGB/resize/normalize ve CPU forward/softmax işlemlerini içerir; UI/ağ ve model yükleme hariçtir.", "",
             "## Sınıf bazında değerlendirme", "", "| Sınıf | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
    for row in class_rows:
        lines.append(f"| {row['class']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['support']} |")
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    mistakes = np.argsort(off_diagonal.ravel())[::-1][:3]
    lines.extend(["", "En sık karıştırılan yönlü sınıf çiftleri:", ""])
    for index in mistakes:
        t, p = divmod(int(index), 10)
        lines.append(f"- {CLASSES[t]} → {CLASSES[p]}: {matrix[t,p]} örnek.")
    lines.extend(["", f"Seçilen epoch'ta train–validation accuracy farkı {(best['train_accuracy']-best['validation_accuracy'])*100:.2f} yüzde puandır. "
                  "Train loss düşerken validation loss artışı aşırı öğrenme işareti olabilir; tek bir dalgalanma yeterli kanıt değildir. "
                  "Confusion matrix hangi hataların yoğunlaştığını gösterir; örnek görselleri tanı koymadan yorumlamayı kolaylaştırır.", "",
                  "## Grafikler", "", "![Loss ve accuracy](learning_curves.png)", "",
                  "![Confusion matrix](confusion_matrix.png)", "",
                  "![Testte ilk doğru ve yanlış örnekler](test_examples.png)", "",
                  "## Uygulama", "", "Proje kökünde `python app.py` komutu Gradio uygulamasını başlatır. "
                  "Kullanıcı bir görüntü yükler ve **Sınıflandır** düğmesine basar. Top-3 sınıf skorları, "
                  "modele verilen 32×32 RGB görüntü ve ölçülen işlem süresi gösterilir. Model yalnızca CIFAR-10'un "
                  "10 sınıfından birini üretir; sınıf dışı nesneleri güvenilir biçimde ayırt edemez. "
                  "Softmax skoru kalibre edilmiş doğruluk veya belirsizlik garantisi değildir. Yerel uygulama çalışır; "
                  "genel internete yayınlandığı iddia edilmez.", "",
                  "## Telefonla çekilen 5 gerçek fotoğraf — bekleyen bölüm", "",
                  "Öğrencinin yeni ödev için telefonuyla çektiği beş fotoğraf henüz sağlanmadı. "
                  "Bu nedenle kişisel fotoğraf accuracy, başarı/başarısızlık yorumu ve görsel sonuçları henüz ölçülmedi. "
                  "Önceki ödevdeki rakam fotoğrafları CIFAR-10 sınıflarıyla uyumlu değildir. "
                  "Kullanıcı fotoğrafları ve gerçek sınıfları eklendikten sonra `evaluate_photos.py` çalıştırılmalıdır. "
                  "Bu çıktı MNIST/CIFAR test görselleri veya internetten alınmış fotoğraflarla doldurulmaz.", "",
                  "## Kaynaklar", "",
                  "- [CIFAR-10 resmi veri seti ve teknik rapor](https://www.cs.toronto.edu/~kriz/cifar.html)",
                  "- [ResNet makalesi](https://arxiv.org/abs/1512.03385)",
                  "- [Torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)",
                  "- [Gradio](https://www.gradio.app/docs/gradio/interface)", ""])
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
