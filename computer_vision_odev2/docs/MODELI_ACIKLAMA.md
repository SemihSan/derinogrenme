# Projeyi açıklama notları

## Problem ve mimari

Görev görüntü sınıflandırmadır: tek görüntü için 10 sınıftan biri seçilir. Nesnenin koordinatını, piksel maskesini veya görüntüdeki tüm nesneleri üretmediği için nesne tespiti/segmentasyon projesi olarak sunulmaz.

ResNet-18, konvolüsyonlarla yerel özellikleri öğrenir; residual bloklar `F(x)+x` biçiminde bağlantı kullanır. Boyut değiştiğinde kısa yol dalındaki dönüşüm boyutları eşitler. BatchNorm katmanları eğitimde batch istatistikleri, değerlendirmede öğrenilmiş running istatistiklerini kullanır. `eval()` bu yüzden önemlidir; `inference_mode()` ise gradyan takibini kapatır.

32×32 CIFAR-10 için ImageNet ResNet stem'ini olduğu gibi kullanmak çözünürlüğü çok erken küçültür. İlk konvolüsyon 3×3 stride-1 yapıldı, başlangıç maxpool kaldırıldı. Son fully connected katman 10 logits üretir. `resnet18(weights=None)` modelin hazır eğitilmiş ağırlık almadığını gösterir; mimariyi torchvision'dan kullanmak hazır model ağırlığı kullanmak anlamına gelmez.

## Veri ayrımı ve normalizasyon

50.000 resmî eğitim görüntüsünde her sınıfın 5.000 örneği vardır. Her sınıftan 500 örnek validation'a ayrılır: 45.000 train, 5.000 validation. Resmî 10.000 test örneği bu ayrımın dışındadır. Seed=42 ve kaydedilmiş indeksler aynı ayrımı tekrar üretir.

RGB kanallarında mean/std yalnızca train'den hesaplanır. Validation veya test istatistiklerini kullanmak geliştirme protokolünü kirletebilir. Augmentation yalnızca optimizer adımlarının girdilerine uygulanır; train/validation metrikleri epoch sonunda aynı ağırlıklarla augmentation olmadan ölçülür.

## Optimizasyon ve loss

AdamW öğrenme oranını gradyan istatistikleriyle adaptif yönetir ve weight decay uygular. CosineAnnealingLR, önceden belirlenmiş epoch bütçesi boyunca LR'yi azaltır. Batch=128; bir epoch train verisinin tamamının işlenmesidir. `zero_grad → forward → loss → backward → step` bir optimizasyon adımıdır.

CrossEntropyLoss, logits üzerinden doğru sınıfın negatif log olasılığını hesaplar. Eğitimde label smoothing=0.05 aşırı keskin sınıf hedeflerini yumuşatır. Eğrilerde raporlanan loss standart, smoothing içermeyen cross entropy'dir; train/validation/test karşılaştırması tutarlı kalır. Eğitimde loss öncesinde ayrıca softmax uygulanmaz. Tahmin skoru için softmax uygulanır; skor kalibrasyon veya doğruluk garantisi değildir.

## Seçim ve değerlendirme

En düşük validation loss'a sahip epoch checkpoint olarak seçilir. Test sonuçları görüldükten sonra model/epoch seçimi yapılmaz. Model bütün epoch'ları tamamlar; en iyi ağırlıkları kaydetmek early stopping ile aynı şey değildir. Tek seed ve tek mimarili deney bir mimarinin diğerine istatistiksel üstünlüğünü kanıtlamaz.

Bir sınıf için precision=`TP/(TP+FP)`, recall=`TP/(TP+FN)`, F1=`2PR/(P+R)`. Macro ortalama her sınıfa eşit ağırlık verir. Weighted F1 her sınıfın örnek sayısına göre ağırlıklıdır. Hiç tahmin edilmeyen/olmayan sınıfta ilgili sıfır-paydalı oran 0 olarak tanımlanır. CIFAR-10 testinde her sınıfın 1.000 örneği olduğu için macro ve weighted F1 eşit olabilir.

Accuracy toplam doğru/örnek sayısıdır. Confusion matrix'te satır gerçek sınıf, sütun tahmindir; diagonal doğru örnekleri gösterir. En sık hatalar yönlüdür: cat→dog sayısı dog→cat ile aynı olmak zorunda değildir.

## Zaman ölçümü

Eğitim süresi epoch'ların optimizer, train/validation değerlendirmesi ve checkpoint yazımını kapsar; indirme ve ortam kurulumunu kapsamaz. Tahmin benchmark'ında ısınmadan sonra 100 tekrar yapılır; median ve p95 raporlanır. CUDA asenkron çalıştığından ölçüm öncesi/sonrası senkronizasyon gerekir. GPU forward zamanı dosya yükleme, ön işleme veya tarayıcı gecikmesi değildir.

Uygulama CPU üzerinde çalışır. Gösterilen işlem süresi RGB/resize/normalize, forward ve softmax/top-k işlemlerini içerir; model bir kez yüklenir ve ilk forward maliyeti açılışta ısınmayla karşılanır. İnternet/ağ gecikmesi ölçülmez.

## Gerçek fotoğraflar ve sınırlar

Fotoğraflar CIFAR-10 sınıflarına ait gerçek nesneler göstermelidir. Bir fotoğrafta birden fazla baskın nesne varsa tek sınıf etiketi belirsiz olabilir. Sınıf dışı bir nesne de model tarafından bu 10 sınıftan birine atanır; "bilinmeyen" sınıfı öğrenilmedi.

32×32'ye indirmek ayrıntı kaybeder. Bu sürüm fotoğrafın tamamını doğrudan kareye resize eder; en-boy oranı farklıysa nesne şekli bozulabilir. Fotoğrafı baştan kareye yakın ve nesne baskın olacak şekilde çekmek veya test protokolünü belirlerken kırpmak bu farkı azaltabilir. Yeni ışık, arka plan, mesafe ve nesne şekilleri distribution shift yaratır. Test başarısının yüksek olması her kişisel fotoğrafta başarı garantilemez. Beş fotoğraftaki yüzde de genel gerçek dünya başarısı olarak sunulamaz. Aynı beş fotoğraftan hataları görüp ayar yaptıktan sonra o görüntüler bağımsız test olmaktan çıkar.

Öğrencinin beş gerçek fotoğrafı henüz eklenmediyse bu bölüm tamamlanmış sayılamaz. Uygulamayı kontrol etmekte kullanılan CIFAR örnekleri veya sentetik test görselleri bu beş fotoğrafın yerine geçmez.
