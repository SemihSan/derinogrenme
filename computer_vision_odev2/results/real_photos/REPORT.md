# Telefonla çekilen 5 gerçek fotoğraf

**Doğru tahmin: 3/5 — accuracy: 60.00%.**

Fotoğraflar kullanıcı tarafından çekilen görüntüler olarak sağlandı; kaynak dosya özetleri predictions.json içindedir. Bu değerlendirme önceden seçilen checkpoint ile yapılmıştır. Başarı yükseltmek için bu görüntüler üzerinde model seçilmez.

| Fotoğraf | Gerçek | Tahmin | Doğru | Skor | İşlem (ms) |
|---|---|---|---|---:|---:|
| images/01.jpeg | cat | cat | Evet | 92.55% | 105.82 |
| images/02.jpeg | automobile | automobile | Evet | 93.00% | 107.56 |
| images/03.jpeg | cat | bird | Hayır | 67.54% | 100.01 |
| images/04.jpeg | cat | airplane | Hayır | 41.04% | 94.71 |
| images/05.jpeg | automobile | automobile | Evet | 53.34% | 85.30 |

![Gerçek fotoğraflar ve model çıktıları](photo_predictions.png)

## Yorum

Yeşil tahminler başarılı, kırmızı tahminler başarısız örneklerdir. Başarılı ve hatalı örneklerde nesnenin kapladığı alan, arka plan, ışık, bulanıklık ve 32×32 görüntüde kalan ayrıntıları karşılaştırın. Yüksek softmax skoru doğru tahmin garantisi değildir. Beş fotoğraf genel gerçek dünya performansını tahmin etmek için yeterli değildir; test accuracy ile bu küçük kişisel grubun accuracy'si eşdeğer ölçümler değildir.

## Fotoğrafa özgü inceleme ve etiket sınırı

Beşinci görsel van tipinde olduğundan automobile etiketi yakın sınıf eşlemesidir. Bu görsel hariç sonuç 2/4 = %50'dir. [Ayrıntılı başarılı/başarısız durum yorumları](OBSERVATIONS.md) ve [bütünlük kaydı](verification.json).
