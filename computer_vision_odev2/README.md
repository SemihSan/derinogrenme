# Computer Vision Ödev 2 — CIFAR-10 + ResNet-18

**Semih · 24120205084 · İstanbul Medeniyet Üniversitesi, Bilgisayar Mühendisliği**

10 sınıflı görüntü sınıflandırma; küçük görüntüler için uyarlanmış ResNet-18, PyTorch ve Gradio. Model sıfırdan eğitilir. Bu proje önceki MNIST/MLP ödevinden ayrıdır; bu ödevde konvolüsyon katmanları kullanılır.

## Ölçülen sonuç

28 Kasım 2026 tarihinde RTX 3070 Laptop GPU üzerinde 20 epoch eğitim tamamlandı. Minimum validation loss ile 20. epoch seçildi; test sonuçları seçimden sonra ölçüldü.

| Metrik | Sonuç |
|---|---:|
| Validation accuracy | %92,18 |
| Test accuracy | **%91,29** |
| Test macro precision | 0,9130 |
| Test macro recall | 0,9129 |
| Test macro F1 | **0,9129** |
| Eğitim süresi | 798,10 s / 13,30 dk |
| Batch-1 GPU forward median | 8,16 ms |
| Batch-1 CPU forward median | 29,43 ms |

[Tam rapor ve istenen proje şablonu](results/main/REPORT.md) · [Modeli açıklama notları](docs/MODELI_ACIKLAMA.md) · [Çalıştırma/doğrulama kaydı](docs/DOGRULAMA.md)

**Gerçek fotoğraf değerlendirmesi:** Kullanıcının 13 Aralık 2026'da sağladığı beş fotoğraf mevcut modelle ölçüldü: **3/5 = %60 top-1 accuracy**. Üç kedi ve iki araç görüntüsü bulunuyor. Son araç van tipinde olduğu için `automobile` yakın sınıf eşlemesi kullanıldı; bu etiket belirsizliğiyle birlikte, son fotoğraf hariç sonuç **2/4 = %50** olarak da raporlandı. [Görseller, hatalar ve değerlendirme](results/real_photos/OBSERVATIONS.md).

## Kurulum

Python 3.12, Windows PowerShell. Komutları bu klasörün içinde çalıştır:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

NVIDIA GPU kullanmıyorsan PyTorch kurulum satırında `cu128` yerine `cpu` kullan. Linux'ta `.venv/Scripts/python.exe` yerine `.venv/bin/python` kullan. CUDA toolkit'i ayrıca derlemek gerekmez; uygun NVIDIA sürücüsü gerekir. Gerçekte kullanılan paket sürümleri kurulum tamamlandıktan sonra `requirements-lock.txt` ile kaydedilir. Bu dosya CUDA wheel'lerini içeriyorsa aynı ortam için PyTorch index'ini ekleyerek kur:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

`venv/ensurepip` sorununda `uv` alternatifi:

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

## Eğitim ve sonuçlar

```powershell
.\.venv\Scripts\python.exe train.py --output results/reproduction
```

`config.json` hiperparametreleri önceden tanımlar: 20 epoch, batch 128, AdamW, başlangıç LR 0.001, weight decay 0.0001, cosine LR scheduler, training label smoothing 0.05, seed 42. GPU varsa otomatik kullanılır; `--device cpu` ile CPU seçilebilir. Dolu sonuç klasörlerine yazılmaz; tekrar çalıştırırken farklı `--output` seç veya bu argümanı çıkar.

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) 60.000 renkli 32×32 görüntü ve 10 sınıf içerir. Resmî train verisi sınıf başına 500 validation örneği ayrılarak **45.000 train / 5.000 validation** yapılır; resmî **10.000 test** ayrı tutulur. Normalizasyon istatistikleri yalnızca train üzerinden hesaplanır. Train için random crop ve horizontal flip kullanılır. Validation ve test augmentasyon içermez. Model/epoch seçimi minimum validation loss ile yapıldıktan sonra test ölçülür; test accuracy'ye göre ayar yapılmaz.

ResNet-18'in ilk katmanı 3×3 stride-1 konvolüsyonla değiştirilir ve başlangıç maxpool kaldırılır; 32×32 girişte ayrıntı korunur. `weights=None`; hazır ağırlık veya ImageNet transfer learning kullanılmaz. Son katman 10 logits üretir. Eğitim loss'u CrossEntropyLoss(label_smoothing=0.05); raporlanan train/validation/test loss karşılaştırılabilir olması için smoothing içermeyen CrossEntropyLoss'tur. Softmax yalnızca skor gösterirken kullanılır.

```mermaid
flowchart LR
    A["RGB 3×32×32"] --> B["3×3 Conv + BN + ReLU<br/>64×32×32"]
    B --> C["2 residual blok<br/>64×32×32"]
    C --> D["2 residual blok<br/>128×16×16"]
    D --> E["2 residual blok<br/>256×8×8"]
    E --> F["2 residual blok<br/>512×4×4"]
    F --> G["Global average pooling<br/>512 özellik"]
    G --> H["Linear → 10 logits"]
```

Eğitim çıktıları:

- `results/main/REPORT.md`: hocanın istediği 16 alanlık şablon, metrikler, süreler ve değerlendirme.
- `results/main/best.pt`: minimum validation loss checkpoint'i; sıfırdan bu projede eğitilmiştir.
- `results/main/selection.json`: testten önce sabitlenmiş epoch ve checkpoint özeti.
- `results/main/learning_curves.png`, `confusion_matrix.png`, `test_examples.png`.
- `results/main/results.json`, `history.csv`, `class_metrics.csv`, `test_predictions.json`.
- `results/main/split_indices.npz`: ayrık train/validation indeksleri.

`results/main/` kayıtlı referans koşudur; yeniden eğitim `results/reproduction/` altında kendi çıktısını oluşturur. Kurulum/veri indirme/son test grafik çizimi eğitim süresine dahil değildir; epoch sonu train/validation ölçümleri ve checkpoint yazımı dahildir. Batch-1 tahmin benchmark'ında ısınma ve CUDA senkronizasyonu uygulanır; CPU ve eğitim cihazı ayrı raporlanır. Model yükleme, ağ ve arayüz bu forward benchmark'ına dahil değildir.

## Çalışan uygulama

```powershell
.\.venv\Scripts\python.exe app.py
```

Terminalde gösterilen [yerel uygulama](http://127.0.0.1:7860) adresini aç. Fotoğraf yükle ve **Sınıflandır** düğmesine bas. En yüksek üç sınıfın skorları, modele verilen 32×32 RGB görüntü ve CPU işlem süresi gösterilir. Kamera girişi de kullanılabilir. Uygulama yerelde çalışır; public paylaşım kapalıdır. Bu bir internet hosting hizmeti değildir.

Uygulamada varsa **CIFAR-10 test örneği** düğmesi veri setinin ilk test görüntüsünü yükler; bu yalnızca uygulamayı denemek içindir ve öğrencinin beş telefon fotoğrafından biri olarak sayılmaz.

Kayıtlı checkpoint yoksa önce eğit. Farklı koşunun modeli için `python app.py --checkpoint results/reproduction/best.pt` kullan. Port doluysa `--port 7861` seç.

Model sınıfları: **uçak, otomobil, kuş, kedi, geyik, köpek, kurbağa, at, gemi, kamyon**. Sınıf dışı nesnelerde de bu 10 sınıftan birini seçer; softmax skoru doğruluk garantisi değildir. Nesne baskın değilse önce fotoğrafını kendin kırpmak yararlı olabilir; model nesne kutusu tespit etmez.

## Telefonla beş gerçek fotoğraf

[Gerçek fotoğraflar ve hazırlama talimatları](real_photos/README.md). Beş JPEG'in orijinalleri, etiketleri, kaynak özetleri ve sonuçları repo'dadır. [Otomatik sonuç tablosu](results/real_photos/REPORT.md) ve [fotoğrafa özgü yorumlar](results/real_photos/OBSERVATIONS.md) birlikte okunmalıdır. Model/ağırlıklar ve ön işleme kişisel fotoğraf sonuçlarıyla değiştirilmedi.

Mevcut beş fotoğrafı kayıtlı sonuçları koruyarak yeniden değerlendirmek için:

```powershell
.\.venv\Scripts\python.exe evaluate_photos.py --output results/real_photos_repeat
```

Tam beş farklı dosya gerektirir. Her fotoğraf için gerçek/predicted sınıf, skor, işlem süresi ve doğru/yanlış sonucu; hepsinin görsel karşılaştırması ve raporu `results/real_photos/` altında oluşur. Beş fotoğraflık doğruluk genel gerçek dünya başarısı olarak yorumlanmaz. Bu görüntülere göre ek geliştirme yapılırsa yeni kişisel test örnekleri ayrılmalıdır.

## Dosyalar ve kontroller

```text
config.json                 Önceden sabitlenmiş deney ayarları
train.py                    Sıfırdan eğitim → validation seçimi → son test
app.py                      Gradio uygulaması
evaluate_photos.py          Beş gerçek fotoğraf değerlendirmesi
cv_project/model.py         CIFAR-ResNet-18 ve checkpoint yükleme
cv_project/data.py          Ayrım, train istatistikleri, ortak ön işleme
cv_project/metrics.py       Accuracy/precision/recall/F1 ve zamanlama
cv_project/inference.py     Uygulama ve fotoğraf değerlendirmesi için tek tahmin hattı
cv_project/reporting.py     Şablonlu rapor, grafikler ve sınıf metrikleri
tests/test_pipeline.py      Ayrım, sızıntı, metrik ve model kontrolleri
real_photos/                Öğrencinin çektiği beş fotoğraf ve gerçek sınıflar
```

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Testler train/validation ayrımının ayrık/tam ve tekrarlanabilir olmasını, istatistiklerin yalnızca train'den hesaplanmasını, bilinen confusion matrix üzerinden precision/recall/F1 doğruluğunu, gradyan akışını, RGB/normalizasyonu ve beş farklı fotoğraf zorunluluğunu denetler. Sentetik test girdileri öğrencinin gerçek fotoğraf sonucu olarak sunulmaz.

## Teslim paketi

```powershell
python build_submission.py
```

Kod, model checkpoint'i, ölçülmüş raporlar, uygulama dosyaları, beş gerçek JPEG ve kişisel değerlendirme sonuçları pakete alınır. `.venv`, önbellek, ham CIFAR-10 verisi ve geçici testler dışarıda tutulur. ZIP'te dosya boyutu/SHA-256 manifesti bulunur. Yerel Markdown bağlantıları ve arşiv içindeki dosyalar kontrol edilir. Varsayılan ZIP mevcutsa farklı `--output` seç; güncel fotoğraflı paket `dist/computer-vision-odev2-final.zip` olarak hazırlanmıştır.

## Kaynaklar

- [CIFAR-10 — veri seti ve teknik rapor](https://www.cs.toronto.edu/~kriz/cifar.html)
- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [Torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
- [Gradio Interface](https://www.gradio.app/docs/gradio/interface)
