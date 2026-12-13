# Telefon fotoğrafları ve yeniden değerlendirme

13 Aralık 2026'da kullanıcı tarafından ZIP içinde beş fotoğraf sağlandı. `images/01.jpeg`, `03.jpeg`, `04.jpeg` kedi; `02.jpeg` otomobil; `05.jpeg` van tipinde araçtır. Son görsel `automobile` yakın sınıfına eşlendi; bu etiket belirsizliği [değerlendirmede](../results/real_photos/OBSERVATIONS.md) açıklanır. Etiketler tahminlerden önce belirlendi. Orijinal JPEG baytları korunur; dosya adları ve özetler `import_provenance.json`, görsel etiket notları `label_notes.json` içindedir.

Sonuç **3/5 = %60**; belirsiz van görseli hariç **2/4 = %50**. Görseller ve otomatik tablo [sonuç raporunda](../results/real_photos/REPORT.md) bulunur.

## Yeni fotoğraflar için hazırlama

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
.\.venv\Scripts\python.exe evaluate_photos.py --output results/real_photos_repeat
```

Komut tam beş farklı dosya gerektirir. Sonuçlar `results/real_photos/REPORT.md`, `predictions.json`, `photo_predictions.png` ve `processed/` altına yazılır. Mevcut sonuçlar korunur; tekrar için yeni `--output` kullan. Doğru/yanlış fotoğrafları, arka plan ve görüntü kalitesiyle birlikte yorumla; yalnızca yüzdeyi yazma.

**Durum:** Beş fotoğraf, etiketler, gerçek tahmin sonuçları ve başarı/başarısızlık yorumları eklendi. Van eşlemesinin sınırı raporda korunur.
