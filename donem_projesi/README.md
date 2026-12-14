# BizPilot Niyet Yönlendirici

Derin Öğrenme dönem projesi · **Semihcan Kadıoğlu · 24120205084 · Bireysel çalışma**

İngilizce müşteri mesajlarını 27 niyetten birine sınıflandıran, ilgili bilgi kategorisini döndüren bir BizPilot AI prototipi. Örneğin “Where is my refund?” mesajı `track_refund` olarak tanınır ve `REFUND` arama filtresi üretilir. Prototipin JSON çıkışı, BizPilot RAG akışında retrieval aşamasına bağlanabilecek bir sözleşme sunar. Entegrasyon henüz canlı BizPilot üzerinde yapılmadı.

| Test | Örnek | TF-IDF accuracy | BiGRU accuracy | TF-IDF macro F1 | BiGRU macro F1 |
|---|---:|---:|---:|---:|---:|
| Ana test | 2.838 | %99,68 | **%99,82** | 0,9965 | **0,9979** |
| Yazım hatası (`Z`) | 4.701 | **%95,11** | %92,43 | **0,9447** | 0,9138 |

TF-IDF yazım hatası kümesinde daha güçlü sonuç verdi. BiGRU, yönergedeki derin öğrenme mimarisi ve canlı demo için kullanılır. [Teknik rapor](RAPOR.md) · [Sunum](output/BizPilot_Donem_Projesi.pptx) · [Ölçümler](results/metrics.json)

## Çalıştır

Python 3.12 ile proje klasöründe:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Tarayıcıda `http://127.0.0.1:7862` aç ve **Yönlendir** düğmesine bas. Repodaki `router.pt` ağırlıklarıyla demo internet gerektirmeden çalışır. Ödeme ve iade mesajlarını dene. Ardından `What is the weather in Rome this weekend?` gir. Bu son örnekte model yanlışlıkla iade politikasını seçer ve otomatik yönlendirir. Sunumda bu davranışı kapsam dışı giriş sınırlaması olarak göster.

## Yeniden üret

```powershell
.\.venv\Scripts\python.exe fetch_data.py
.\.venv\Scripts\python.exe train.py --output reproduction
```

`fetch_data.py` sabit Bitext sürümünü indirir ve SHA-256 ile doğrular. Ham veri dosyası repo dışında tutulur. `train.py` CUDA varsa kullanır. Arayüz CPU'da çalışır. Referans analizi için `python analyze.py` kaydedilmiş `results/` ağırlıklarını ve tahmin kayıtlarını okur. Yeniden eğitilen checkpoint'i denemek için `python app.py --checkpoint reproduction/router.pt` kullan.

- `train.py`: veri hazırlama, iki model, doğrulama ile seçim ve değerlendirme
- `router.py`: tokenizasyon, BiGRU, tahmin ve yönlendirme
- `app.py`: Gradio arayüzü ve `/route` uç noktası
- `results/`: seçim kaydı, eğitim eğrisi, ölçümler, denetim ve model ağırlıkları
- `output/`: teslim sunumu

Kaynak veri [Bitext Customer Support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset), lisansı CDLA-Sharing-1.0. Kullanılan ham veri sürümü `430d1a8`.
