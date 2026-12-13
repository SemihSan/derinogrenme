# Çalıştırma ve doğrulama kaydı

28 Kasım 2026 tarihinde `python train.py --output results/main --device cuda` çalıştırıldı. CIFAR'a uyarlanmış ResNet-18 rastgele ağırlıklardan 20 epoch eğitildi. ImageNet veya başka bir hazır checkpoint kullanılmadı. Eğitim 798,10 saniye sürdü; resmî testte %91,29 accuracy ve 0,912912 macro F1 elde edildi. Minimum validation loss ile 20. epoch seçildi.

## Veri ve sonuç bütünlüğü

- CIFAR-10 arşivi resmî Toronto sunucusundan indirildi; yayımlanmış MD5 değeri `c58f30108f718f92721af3b95e74349a` ile eşleşti. Kaynak indirme yavaş olduğundan kalan kısım HTTP range bağlantılarıyla tamamlandı; birleştirilmiş dosya hash doğrulamasından sonra torchvision'a verildi.
- 45.000 train / 5.000 validation indeksinin ayrık olduğu ve resmî 50.000 train görüntüsünü eksiksiz kapsadığı doğrulandı.
- Seçilen epoch'un minimum validation loss'a karşılık geldiği ve checkpoint SHA-256 özetinin `selection.json` ile eşleştiği doğrulandı.
- Kaydedilmiş 10.000 test tahmininden accuracy, macro precision/recall/F1, weighted F1 ve confusion matrix yeniden hesaplandı; `results.json` ile birebir eşleşti.
- Confusion matrix toplamı 10.000. Her sınıfın support'u 1.000.
- Eğitimde kaydedilen kaynak dosya özetleri güncel eğitim kaynaklarıyla eşleşti. Model mimarisi/öğrenme algoritması test sonucuna bakılarak değiştirilmedi.
- Öğrenme eğrileri, confusion matrix ve ilk 12 doğru/ilk 12 yanlış test örneği görsel olarak kontrol edildi.

## Yazılım ve uygulama kontrolleri

`python -m unittest discover -s tests -v`: **6 test geçti**. Veri ayrımı, train normalizasyonu, bilinen örnekler üzerinde precision/recall/F1, gradyan akışı, RGB/alpha ön işleme ve beş farklı gerçek dosya zorunluluğu kontrol edildi. Sentetik test girdileri gerçek fotoğraf sonucu olarak raporlanmadı.

`evaluate_photos.py`, gerçek fotoğraf manifesti boşken açık hata vererek ölçüm yapmayı reddetti. Eksik beş fotoğraf yerine veri seti örneği kullanılmadı.

`python app.py` Gradio'yu yerel `http://127.0.0.1:7860` adresinde başlattı. Ego tarayıcısında dosya seçiciyle **CIFAR-10 resmî test indeks 0** görüntüsü yüklendi ve **Sınıflandır** düğmesine basıldı. Arayüzde Kedi (cat), %95,93 model skoru, top-3 sınıflar, büyütülmüş 32×32 girdi ve 49,69 ms işlem süresi görüldü. Bu tek UI ölçümü genel benchmark değildir; rapordaki CPU forward ölçümüyle farklı kapsamı vardır. Tarayıcıdaki render edilmiş metin [app_validation.json](app_validation.json) içinde saklandı.

Tarayıcı ekran görüntüsü alma iki denemede zaman aşımına uğradı. Bu nedenle uygulama ekran görüntüsü üretildiği iddia edilmez; başarılı yükleme/tahmin akışı tarayıcının render edilmiş DOM/snapshot çıktısıyla doğrulandı. Uygulama localhost üzerinde çalışır; internete yayınlanmadı.

## Gerçek fotoğraflar — 13 Aralık 2026 güncellemesi

Kullanıcı beş farklı JPEG içeren ZIP sağladı. Dosyalar değişmeden korundu, etiketler tahminlerden önce görsel incelemeyle belirlendi. Kayıtlı `best.pt` ve aynı ön işleme ile **3/5 (%60)** elde edildi. Yakın çekim kedi ve iki araç doğru; kaldırımdaki kedi kuş, banktaki kedi uçak olarak tahmin edildi. Son görsel van tipinde olduğundan automobile yakın sınıf eşlemesi koşulludur; o görsel hariç **2/4 (%50)** ayrıca raporlanır.

Kaynak ZIP/JPEG özetleri, modelin seçimdeki checkpoint özetiyle eşleşmesi, beş farklı dosya bulunması ve ölçülen doğruluk kontrol edildi. Model ve inference kaynakları değiştirilmedi; eğitim/test metrikleri yeniden ayarlanmadı. [Görsel sonuçlar ve fotoğrafa özgü yorumlar](../results/real_photos/OBSERVATIONS.md), [bütünlük kaydı](../results/real_photos/verification.json).
