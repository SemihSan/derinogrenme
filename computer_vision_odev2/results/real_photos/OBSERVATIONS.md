# Gerçek fotoğrafların değerlendirilmesi

13 Aralık 2026 tarihinde kullanıcı `WhatsApp Unknown 2026-12-13 at 19.52.23.zip` arşivinde beş fotoğraf sağladı. Arşivdeki JPEG dosyalarının baytları değiştirilmeden `real_photos/images/01.jpeg`–`05.jpeg` olarak kaydedildi. Orijinal dosya adları ve SHA-256 özetleri `real_photos/import_provenance.json` içindedir. Görsel incelemeyle belirlenen gerçek etiketler, model tahminleri alınmadan `real_photos/labels.csv` dosyasına yazıldı.

Önceden validation loss ile seçilen **ResNet-18, epoch 20** checkpoint'i kullanıldı. Model yeniden eğitilmedi. Eğitimdeki normalizasyon ve mevcut RGB → 32×32 bilinear resize → normalize → tahmin hattı korundu. Elle kırpma, yön düzeltme denemeleri, arka plan temizleme veya iyi sonuç veren fotoğraf seçimi yapılmadı. Kaynak dosyaları ve model özetleri [doğrulama kaydında](verification.json) bulunur.

## Sonuçlar ve fotoğrafa özgü yorumlar

| Fotoğraf | Gerçek sınıf | Tahmin | Skor | Sonuç ve yorum |
|---|---|---|---:|---|
| 01 | Kedi | Kedi | %92,55 | Doğru. Yakın çekim; yüz ve gövde kadrajın büyük bölümünde. Arka planda eşya olmasına rağmen temel şekil 32×32 girdide korunmuş görünüyor. |
| 02 | Otomobil | Otomobil | %93,00 | Doğru. Gece, yansıma ve birden fazla araç var; belirgin araçlar aynı hedef sınıfında. Bu sonuç tek nesneli görüntü kadar temiz bir deney değil, fakat görüntü düzeyinde automobile etiketiyle uyumlu. |
| 03 | Kedi | Kuş | %67,54 | Yanlış. Kedi kadrajın küçük bir bölümünü kaplıyor; bitki ve kaldırım baskın. 32×32 görüntüde yüz/kulak gibi ayırıcı ayrıntılar büyük ölçüde kayboluyor. Bu, olası bir hata etkeni; modelin hangi piksele dayanarak karar verdiği bu deneyde ölçülmedi. |
| 04 | Kedi | Uçak | %41,04 | Yanlış. Bank üzerinde uzanan kedi fotoğrafta dikey yönelimde; bank çizgileri ve beden şekli baskın. Kedi ikinci sırada (%21,71), kamyon üçüncü sırada (%21,69). Perspektif, yönelim ve ayrıntı kaybı olası etkenler; kesin neden ayrıştırılmadı. |
| 05 | Otomobil (operasyonel eşleme) | Otomobil | %53,34 | Belirlenen etiketle uyumlu. Hafif ticari/van gövdesi CIFAR-10'un temiz bir sedan örneği değil; ayrı bir van sınıfı yok. Automobile en yakın etiket olarak tahminden önce seçildi. Cam/silecek, geniş arka plan ve kısmi örtülme de var. Bu örneğin etiket belirsizliği ayrıca dikkate alınmalı. |

**Top-1 doğruluk: 3/5 = %60.** Gerçek sınıfın ilk üç tahminde bulunma oranı **4/5 = %80**; bu, istenen top-1 accuracy'nin yerine geçmez. Üç kedi fotoğrafından biri top-1 doğru tanındı. İki araç fotoğrafı, van için aşağıdaki varsayım altında doğru sayıldı.

## Van etiketinin duyarlılık analizi

CIFAR-10 automobile sınıfı sedan/SUV türü araçları, truck sınıfı büyük kamyonları kapsar; van/light commercial için ayrı sınıf yoktur. Son fotoğraf için `automobile` etiketi bu projede kullanılan **yakın sınıf eşlemesidir**, veri setinin bu araç türünü açıkça kapsadığı iddiası değildir. Bu fotoğrafın doğru sayılması koşulludur. Etiket notları `real_photos/label_notes.json` dosyasında tutulur.

Son fotoğraf hariç tutulursa dört belirgin sınıf içi fotoğrafta **2/4 = %50** elde edilir. Beşli sonuç istenen beş görüntünün tamamını gösterir; dörtlü sonuç ise belirsiz etiketin etkisini açıklar. Sıkı biçimde CIFAR-10 sınıf tanımına uyan beş örnek istenirse son görselin yerine net bir sedan/kedi gibi başka bir fotoğraf tercih edilebilir; mevcut ölçüm gizlenmez veya geriye dönük değiştirilmez.

## Genel değerlendirme

Resmî CIFAR-10 test accuracy'si **%91,29**, bu küçük gerçek fotoğraf grubunun koşullu accuracy'si **%60** oldu. Bu karşılaştırma yeni ışık, arka plan, nesne ölçeği, perspektif ve çözünürlük farklarıyla oluşan distribution shift'i gözlemlemeyi sağlar. Düşüşün tamamını tek başına model mimarisine, fotoğraf kalitesine veya bir ön işleme işlemine bağlayan kontrollü deney yapılmadı.

Özellikle 03 ve 04 numaralı fotoğraflar, doğru nesne sınıfı görüntüde bulunsa bile tüm görüntüyü 32×32'ye indirmenin sınıflandırmayı zorlaştırabileceğini gösterir. Gelecekte yalnızca train/validation geliştirmesinde nesne ölçeği ve yönelim çeşitliliği, önceden belirlenmiş kırpma protokolü veya daha büyük çözünürlükte uygun bir model incelenebilir. Bu beş fotoğrafın hatalarına göre ayar yapılıp tekrar ölçülürse sonuç geliştirme sonucu sayılmalı; bağımsız değerlendirme için yeni görüntüler ayrılmalıdır.

Bu grup üç kedi ve iki araç fotoğrafı içerir; on sınıfın tamamını kapsamaz. Beş örnek, genel gerçek dünya accuracy'sini veya güvenilir sınıf bazında precision/recall tahminini sağlamaz. Kullanıcının bu fotoğrafları sunduğu kaydedildi; çekim zamanı veya çekeni dosya adına bakarak bağımsız doğruladığımız iddia edilmez.

Tahmin süreleri tek geçişte RGB/resize/normalize + CPU forward/softmax/top-k kapsamındadır; model yükleme, dosya açma ve UI/ağ dahil değildir. Yüksek çözünürlüklü fotoğraf ön işleme maliyeti nedeniyle eğitim raporundaki yalnızca 32×32 forward benchmark'ıyla birebir hız karşılaştırması yapılmaz.

![Orijinal fotoğraflar ve modele verilen 32×32 girdiler](photo_predictions.png)

[Rakamlarla otomatik sonuç tablosu](REPORT.md)
