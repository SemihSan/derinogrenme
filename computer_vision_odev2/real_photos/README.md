# Telefonunla çekilecek beş farklı fotoğraf

Bu ödev için **kendi telefonunla beş farklı fotoğraf** çek. Aynı sınıftan birkaç farklı fotoğraf kabul edilir; beş farklı sınıf zorunlu değildir. İnternetten indirilen görselleri veya veri seti örneklerini kendi fotoğrafın olarak kullanma.

Model sınıfları: `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`.

Kolay bir seçim: sokaktaki iki farklı otomobil, bir kedi, bir köpek ve bir kuş. Bunlar öneri; gerçekte erişebildiğin nesneleri kullan. Gemi veya kamyon fotoğrafı da ekleyebilirsin. CIFAR-10'da otomobil sedan/SUV gibi araçlar; truck büyük kamyondur. Pickup bu veri setinde açıkça ikisine de dahil edilmez. Rakam, klavye, telefon, insan veya kıyafet bu modelin sınıfları arasında değildir.

Nesne net ve mümkün olduğunca belirgin olsun. Fotoğraf birkaç baskın sınıf içeriyorsa hangisini etiketlediğini açıklamak zorlaşır. Fotoğraflar 32×32'ye indirileceği için uzaktaki küçük nesneler ayrıntı kaybedebilir.

1. Orijinalleri `images/01.jpg` ... `images/05.jpg` olarak kaydet (PNG/JPEG kullanılabilir).
2. `labels.csv` dosyasında dosya yolu ve gerçek sınıfı belirt:

```csv
file,label
images/01.jpg,automobile
images/02.jpg,cat
images/03.jpg,dog
images/04.jpg,bird
images/05.jpg,automobile
```

Bu tablo biçim örneğidir; etiketleri gerçekten çektiğin fotoğraflara göre doldur. Etiketleri model tahmininden bağımsız belirle.

3. Proje kökünde:

```powershell
.\.venv\Scripts\python.exe evaluate_photos.py
```

Komut tam beş farklı dosya gerektirir. Sonuçlar `results/real_photos/REPORT.md`, `predictions.json`, `photo_predictions.png` ve `processed/` altına yazılır. Mevcut sonuçlar korunur; tekrar için yeni `--output` kullan. Doğru/yanlış fotoğrafları, arka plan ve görüntü kalitesiyle birlikte yorumla; yalnızca yüzdeyi yazma.

**Durum:** Beş fotoğraf henüz sağlanmadı; bu bölümün ölçümü ve fotoğrafa özgü yorumları bekliyor.
