# BizPilot için BiGRU tabanlı müşteri niyeti yönlendirici

**Semihcan Kadıoğlu · 24120205084**

**Görev dağılımı:** Bireysel proje. Veri hazırlama, model karşılaştırması, hata analizi ve demo.

## 1. Problem

BizPilot'ın destek senaryosunda gelen mesajın amacı, bilgi tabanında arama yapılmadan önce belirlenir. Bir iade takibi ile sipariş takibi benzer ifadeler içerir ama farklı bilgi bölümlerine gider. Bu proje bir mesajdan tek bir niyet, top-3 sınıf skoru ve BizPilot retrieval aşamasına uygun bir kategori filtresi üretir. Örneğin `track_refund` için çıktı `{"category":"REFUND"}` olur. Arayüz yerel prototiptir. Uçtan uca RAG cevap kalitesi ve canlı işletme entegrasyonu bu deneyde ölçülmedi.

## 2. Veri ve deney protokolü

Bitext'in hibrit sentetik İngilizce müşteri desteği veri setinde 26.872 satır var. Girdi `instruction`, hedef `intent`. `category`, modelin tahmin ettiği niyetten arama kategorisine eşleme için kullanılır. `response` alanı model girdisine dahil edilmedi. CSV'de 27 niyet, 11 kategori gözlendi. Her niyette ham 950–1.000 örnek vardı. Sağlayıcının açıklama metni 10 kategori derken yüklenen CSV'nin `category` sütununda 11 farklı değer vardır. Sayımlar deneyde kullanılan CSV'ye dayanır. [Bitext veri kartı ve lisansı](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).

NFKC, küçük harf, tokenizasyon, placeholder ve sayı genelleme uygulandı. Aynı normalize metne sahip satırlardan yalnızca biri tutuldu. 3.251 tekrar birleştirildi, çelişkili veya boş grup düşmedi. Normalize bir grubun herhangi bir orijinal üyesinde sağlayıcının yazım/biçim hatası etiketi `Z` varsa grup ayrı stres testine ayrıldı. Kalan grup niyete göre tabakalı bölündü. Ana testte her sınıftan 41–120 örnek vardır. Tam metin özeti çakışması yoktur. Benzer şablonların bölümler arasında tekrar etmesi hâlâ mümkündür.

| Bölüm | Örnek | Kullanım |
|---|---:|---|
| Train | 13.244 | Sözlük, TF-IDF ve iki modelin uyumu |
| Validation | 2.838 | BiGRU epoch ve eşik seçimi |
| Ana test | 2.838 | Aynı veri ailesinde niyet sınıflandırma |
| Yazım hatası stres testi | 4.701 | Eğitimde tutulmayan `Z` örnekleri |

## 3. Literatür ve mimari seçimi

**TF-IDF + lojistik regresyon.** Kelime ve ikili kelime dizilerini seyrek özellik olarak kullanır. Wang ve Manning, duygu ve konu sınıflandırmasında basit unigram/bigram taban çizgilerinin güçlü olabileceğini gösterir. Çalışmaları farklı veri ve görevleri kapsar. Bu projedeki lojistik regresyon ölçümü aynı Bitext ayrımlarıyla ayrıca yapılmıştır. [Wang ve Manning, 2012](https://aclanthology.org/P12-2018/).

**GRU.** Cho ve arkadaşlarının RNN Encoder–Decoder çalışmasındaki kapılı yapı, önceki bilgiyi ne kadar taşıyacağına öğrenilen kapılarla karar verir. Bu projede iki yönlü GRU, kısa bir istek içindeki önceki ve sonraki sözcükleri bağlama dahil eder. Örneğin `track` sözcüğünü `order` ve `refund` ile birlikte yorumlayabilir. İlk çalışma makine çevirisi üzerinedir. Bu projede decoder yerine sınıflandırma başlığı kullanılır. [Cho ve ark., 2014](https://arxiv.org/abs/1406.1078).

**Kapsam dışı istek.** Larson ve arkadaşları, desteklenen niyetleri sınıflandırma ile kapsam dışı mesajı ayırt etme görevlerinin ayrı ölçülmesi gerektiğini gösterir. Bu projedeki skor eşiği yalnızca sınıf içi validation'da belirlendi. Harici birkaç demo mesajı bir OOD benchmark oluşturmaz. [Larson ve ark., 2019](https://arxiv.org/abs/1909.02027).

## 4. Eğitim

| Parça | Ölçülen koşunun ayarı |
|---|---|
| Girdi | 40 tokene kadar, sağda padding. Train sözlüğü 481 öğe, min frekans 2 |
| BiGRU | Embedding 96 → BiGRU 96/yön → pad maskeli max pool → dropout 0,25 → 27 logit |
| Başlangıç ve loss | Rastgele başlangıç, CrossEntropyLoss. Softmax skor çıktısında kullanılır |
| Optimizer | AdamW, LR 0,003, weight decay 0,0001, gradient clip 1,0 |
| Eğitim | Batch 128, 12 epoch, seed 42, RTX 3070 Laptop GPU, PyTorch 2.11.0+cu128 |
| Baseline | Word unigram/bigram TF-IDF, min_df=2, lojistik regresyon C=4 |
| Model seçimi | Minimum validation CE, epoch 12. Model özeti `selection.json` içinde |
| Eşik | Validation'da ≥%95 doğru ve ≥%10 kapsama sağlayan önceden belirlenmiş 0,30–0,95 gridde en düşük uygun eşik. Seçilen 0,30 |

BiGRU 163.131 parametreye sahiptir. Eğitim döngüsü ve validation 35,8 sn, TF-IDF özellik çıkarımı ve LR uyumu 3,46 sn sürdü. Bunlar aynı donanım ve ölçüm kapsamına ait bir hız karşılaştırması değildir. Isınmış CPU üzerinde tek kısa mesajın tokenizasyon–tahmin–top-3 medyanı 100 tekrarda yaklaşık 3,39 ms. Sunucu/UI süresi dahil değildir.

## 5. Sonuçlar ve hata analizi

| Test | Model | Accuracy | Macro F1 |
|---|---|---:|---:|
| Ana test | TF-IDF + LR | %99,68 | 0,9965 |
| Ana test | BiGRU | %99,82 | 0,9979 |
| Yazım hatası | TF-IDF + LR | %95,11 | 0,9447 |
| Yazım hatası | BiGRU | %92,43 | 0,9138 |

![Öğrenme eğrisi ve test karşılaştırması](results/learning_and_results.png)

BiGRU ana testte 5 hata yaptı. Hatalardan biri `track_order` → `track_refund`. Stres testindeki en sık üç hata `get_invoice` → `check_invoice` (27), `check_payment_methods` → `delivery_options` (26) ve `payment_issue` → `registration_problems` (23). Kelime tabanlı sözlük daha önce görülmeyen yazımları `<unk>` ile birleştirir. Bu, gözlenen düşüşe katkı sağlayabilecek bir mekanizmadır. Bunu izole etmek için karakter tabanlı bir ablasyon yapılmadı.

Eşik, ana testte 2.838/2.838 mesajı ve stres testinde 4.674/4.701 mesajı kabul etti. Stres testinde kabul edilenlerde accuracy %92,81 oldu. Az sayıda örneği incelemeye almak kapsam dışı davranışı güvenilir hâle getirmedi. “What is the weather in Rome this weekend?” sorusu `%64,24` skorla `check_refund_policy` olarak yanlış yönlendirildi. Belirsiz “I need help with something that happened yesterday.” girdisi de `%33,93` skorla `place_order` olarak otomatik geçti. Bulgular bir sonraki sürümde ayrı bir kapsam dışı validation/test kümesi ve karakter veya subword temsili değerlendirmek için gerekçe sunuyor.

Bitext'in hibrit sentetik yapısı ve olası şablon benzerliği, yüksek ana test skorunun gerçek destek kayıtlarına genellenmesini sınırlar. Ayrıca `Z` grubu kendine özgü dil varyasyonları içerebilir. Başarı farkı kontrollü bir yazım müdahalesinin nedensel etkisi olarak yorumlanamaz. Macro F1 her niyete eşit ağırlık verir ve çalışma tek seed ile yapıldı.

## 6. Canlı demo ve yeniden üretilebilirlik

`python app.py`, ardından `http://127.0.0.1:7862`. Canlı sunumda önce ödeme sorusuyla `PAYMENT` filtresini, sonra iade sorusuyla `REFUND` filtresini göster. Son olarak hava durumu örneğinin hatalı yönlendirmesini gösterip kapsam dışı ölçüm gereksinimini açıkla. Yerel Gradio `/route` çağrısı ile ödeme çıktısı ve hava durumu hatası doğrulandı. Top-3 çıktıları [demo kaydında](results/analysis.json), model ve split denetimleri [seçim kaydında](results/selection.json) ve [veri bölümü özetlerinde](results/splits.json).

Sunum problem ve veri, literatür, çözüm, sonuçlar ve canlı demo sırasını izler. [10 slaytlık PowerPoint](output/BizPilot_Donem_Projesi.pptx).
