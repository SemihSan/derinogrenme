# Computer Vision Ödev 2 — Proje Raporu

**Semih — 24120205084**

Bu rapordaki sayısal değerler tamamlanmış eğitim ve son test ölçümlerinden oluşturulmuştur.

## İstenen proje şablonu

| Alan | Öğrenci yanıtı |
|---|---|
| Project Title | CIFAR-10 ile ResNet-18 Tabanlı Görüntü Sınıflandırma |
| Problem / Task | Tek görüntüdeki baskın nesneyi 10 sınıftan birine atama; görüntü sınıflandırma |
| Dataset | CIFAR-10: 60.000 renkli 32×32 görüntü, 10 sınıf; 45.000 train / 5.000 validation / 10.000 test |
| Dataset URL | https://www.cs.toronto.edu/~kriz/cifar.html |
| Model Architecture | CIFAR'a uyarlanmış ResNet-18, 3×3 stride-1 ilk konvolüsyon, başlangıç maxpool kaldırıldı, FC(10); weights=None |
| Input Size | 3×32×32 RGB |
| Hyperparameters | LR=0.001; batch=128; epoch=20; weight decay=0.0001; label smoothing=0.05; seed=42; cosine LR scheduler |
| Optimizer | AdamW; weight decay ile düzenleme ve adaptif gradyan adımları |
| Activation / Output Function | Hidden: ReLU, residual bağlantılar ve BatchNorm; çıkış: 10 logits; yalnızca tahmin skorları için softmax |
| Loss Function | Eğitim: CrossEntropyLoss(label_smoothing=0.05); raporlanan train/val/test loss: smoothing olmadan CrossEntropyLoss |
| Evaluation Metrics | Accuracy; sınıf bazında Precision/Recall/F1; macro Precision/Recall/F1; weighted F1; confusion matrix |
| Training Environment | Python 3.12.10; PyTorch 2.11.0+cu128; torchvision 0.26.0+cu128; CUDA 12.8; NVIDIA GeForce RTX 3070 Laptop GPU |
| Best Performance | Epoch 20: validation accuracy 92.18%; validation loss 0.2741; son test accuracy 91.29%, macro F1 0.9129 |
| Inference Time | Batch=1 forward: eğitim cihazı median 8.155 ms, p95 11.391 ms; uygulama CPU median 29.428 ms, p95 33.023 ms |
| Deployment Technology | Gradio; yerel web uygulaması, RGB görüntü girişi, top-3 sınıf skorları, 32×32 giriş ön izlemesi ve işlem süresi |
| Repository | https://github.com/SemihSan/derinogrenme/tree/main/computer_vision_odev2 |

## Veri ve eğitim protokolü

Resmî 50.000 eğitim görüntüsünden her sınıftan sabit seed ile 500 örnek validation'a ayrıldı. Test kümesinin 10.000 örneği eğitim ve seçimde kullanılmadı. Ayrım indeksleri split_indices.npz içindedir. Normalizasyon mean/std yalnızca 45.000 train örneğinden kanal bazında hesaplandı. Augmentation yalnızca eğitim batch'lerinde RandomCrop(32,padding=4) ve p=0.5 yatay çevirme içerir.

Normalizasyon: mean=[0.4918399328533497, 0.4825411911934915, 0.44681958341843686], std=[0.24705073072319012, 0.24354212224302474, 0.26169221308322804].

Model 11,173,962 öğrenilebilir parametre içerir. Rastgele ağırlıklarla sıfırdan eğitildi; ImageNet veya başka bir hazır model ağırlığı kullanılmadı. ResNet'in residual bağlantıları, daha derin ağda gradyan akışını kolaylaştırır. 32×32 görüntülerde ilk 7×7 stride-2 stem ve maxpool yerine küçük görüntü ayrıntılarını koruyan 3×3 stride-1 stem kullanıldı.

Checkpoint yalnızca minimum validation loss ile seçildi; tüm epoch'lar tamamlandı, early stopping uygulanmadı. selection.json test ölçülmeden önce epoch'u ve ağırlık SHA-256 özetini sabitler. Test sonuçlarıyla ayar yapılmadı. Train ve validation eğrileri aynı epoch sonu ağırlıklarıyla, augmentation olmadan eval modunda ölçülür. Tek seed ile yapılan çalışma istatistiksel üstünlük kanıtı değildir; farklı sürüm/donanım birebir aynı sonucu garanti etmez.

## Ölçülen performans

| Metrik | Sonuç |
|---|---:|
| Seçilen epoch train loss | 0.0934 |
| Seçilen epoch validation loss | 0.2741 |
| Seçilen epoch train accuracy | 98.57% |
| Seçilen epoch validation accuracy | 92.18% |
| Test loss | 0.2940 |
| Test accuracy | 91.29% |
| Macro precision | 0.9130 |
| Macro recall | 0.9129 |
| Macro F1 | 0.9129 |
| Weighted F1 | 0.9129 |
| Eğitim süresi | 798.10 saniye (13.30 dakika) |

Eğitim süresi optimizer adımlarını, her epoch tam train/validation ölçümünü ve checkpoint yazımını içerir; veri indirme, kurulum, son test, grafik ve tahmin benchmark'ı hariçtir. Tahmin benchmark'ı 10 ısınma adımı ve 100 tekrar ile batch=1 ölçer. CUDA zamanlamasında senkronizasyon uygulanır. Forward ölçümü model yükleme, dosya okuma, resize, cihaz transferi ve tarayıcı/ağ gecikmesini içermez. Uygulamanın gösterdiği süre ise ısınmış modelle RGB/resize/normalize ve CPU forward/softmax işlemlerini içerir; UI/ağ ve model yükleme hariçtir.

## Sınıf bazında değerlendirme

| Sınıf | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| airplane | 0.9059 | 0.9340 | 0.9197 | 1000 |
| automobile | 0.9658 | 0.9600 | 0.9629 | 1000 |
| bird | 0.8927 | 0.8820 | 0.8873 | 1000 |
| cat | 0.8134 | 0.8110 | 0.8122 | 1000 |
| deer | 0.8990 | 0.9260 | 0.9123 | 1000 |
| dog | 0.8606 | 0.8580 | 0.8593 | 1000 |
| frog | 0.9424 | 0.9320 | 0.9372 | 1000 |
| horse | 0.9409 | 0.9230 | 0.9319 | 1000 |
| ship | 0.9540 | 0.9530 | 0.9535 | 1000 |
| truck | 0.9557 | 0.9500 | 0.9529 | 1000 |

En sık karıştırılan yönlü sınıf çiftleri:

- cat → dog: 84 örnek.
- dog → cat: 81 örnek.
- cat → bird: 31 örnek.

Seçilen epoch'ta train–validation accuracy farkı 6.39 yüzde puandır. Train loss düşerken validation loss artışı aşırı öğrenme işareti olabilir; tek bir dalgalanma yeterli kanıt değildir. Confusion matrix hangi hataların yoğunlaştığını gösterir; örnek görselleri tanı koymadan yorumlamayı kolaylaştırır.

## Grafikler

![Loss ve accuracy](learning_curves.png)

![Confusion matrix](confusion_matrix.png)

![Testte ilk doğru ve yanlış örnekler](test_examples.png)

## Uygulama

Proje kökünde `python app.py` komutu Gradio uygulamasını başlatır. Kullanıcı bir görüntü yükler ve **Sınıflandır** düğmesine basar. Top-3 sınıf skorları, modele verilen 32×32 RGB görüntü ve ölçülen işlem süresi gösterilir. Model yalnızca CIFAR-10'un 10 sınıfından birini üretir; sınıf dışı nesneleri güvenilir biçimde ayırt edemez. Softmax skoru kalibre edilmiş doğruluk veya belirsizlik garantisi değildir. Yerel uygulama çalışır; genel internete yayınlandığı iddia edilmez.

## Telefonla çekilen 5 gerçek fotoğraf

13 Aralık 2026'da kullanıcı beş farklı fotoğraf sağladı: üç kedi ve iki araç. Önceden seçilen aynı ResNet-18 checkpoint'i ve ön işleme ile, görüntüleri elle kırpmadan **3/5 = %60 top-1 accuracy** elde edildi. Kişisel fotoğraf sonuçlarıyla model yeniden eğitilmedi veya model/epoch seçilmedi.

| Fotoğraf | Gerçek | Tahmin | Sonuç |
|---|---|---|---|
| 01 — yakın çekim kedi | cat | cat | Doğru |
| 02 — gece otomobiller | automobile | automobile | Doğru |
| 03 — kaldırımda küçük kedi | cat | bird | Yanlış |
| 04 — bankta yatan kedi | cat | airplane | Yanlış |
| 05 — van tipi araç | automobile (yakın sınıf eşlemesi) | automobile | Etiket varsayımı altında doğru |

Son araç hafif ticari/van tipindedir; CIFAR-10'da ayrı bir van sınıfı bulunmaz. Automobile etiketine eşleme tahmin görülmeden yapıldı, ancak temiz bir sınıf içi etiket olarak kesin kabul edilmez. Bu fotoğraf hariç duyarlılık sonucu **2/4 = %50**'dir. Beşli %60 sonucu bu sınıf eşlemesine koşulludur; yorumda bu sınır göz ardı edilmemelidir.

Yakın çekim kedide ayırıcı özellikler belirginken, 03'te nesne kadrajda küçük kalır; 04'te yönelim ve bank çizgileri farklıdır. Bunlar 32×32'ye indirgeme ile birlikte olası hata etkenleridir. Kontrollü bir nedensel test yapılmadığından hataların tek nedeninin bunlar olduğu söylenemez. Resmî testteki %91,29 ile bu küçük grubun %60 sonucu farklı dağılım ve sınıf kapsamlarına aittir. Beş örnek genel gerçek dünya başarısını tahmin etmek için yeterli değildir.

[Rakamlarla ölçüm tablosu](../real_photos/REPORT.md) · [Başarılı/başarısız fotoğrafların yorumu ve etiket sınırı](../real_photos/OBSERVATIONS.md)

![Kullanıcının beş fotoğrafı ve 32×32 model girdileri](../real_photos/photo_predictions.png)

## Kaynaklar

- [CIFAR-10 resmi veri seti ve teknik rapor](https://www.cs.toronto.edu/~kriz/cifar.html)
- [ResNet makalesi](https://arxiv.org/abs/1512.03385)
- [Torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
- [Gradio](https://www.gradio.app/docs/gradio/interface)
