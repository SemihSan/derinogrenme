"""Yerel uygulama: python app.py"""
import argparse
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

from cv_project.inference import Predictor


def build_app(checkpoint):
    predictor = Predictor(checkpoint, "cpu")
    # Modeli yükleme/ilk forward maliyeti kullanıcıya gösterilen ısınmış süreye katılmaz.
    predictor.predict(Image.new("RGB", (32, 32), "gray"))

    def classify(image):
        if image is None:
            raise gr.Error("Önce bir görüntü yükleyin.")
        result = predictor.predict(image)
        first = result["top3"][0]
        note = (f"**Tahmin:** {first['label_tr']} ({first['class']})\n\n"
                f"**Model skoru:** %{first['score']*100:.2f}\n\n"
                f"**İşlem süresi:** {result['pipeline_ms']:.2f} ms — RGB/resize/normalize + CPU tahmin; UI/ağ hariç.")
        return result["scores"], result["input_preview"].resize((256, 256), Image.Resampling.NEAREST), note

    with gr.Blocks(title="CIFAR-10 Görüntü Sınıflandırma") as demo:
        gr.Markdown("# Görüntüden nesne sınıfı\nCIFAR-10 üzerinde sıfırdan eğitilmiş **ResNet-18** · Semih / 24120205084")
        gr.Markdown("Bir nesneyi belirgin gösteren fotoğraf yükleyin. Gerekirse nesnenin etrafını önce kırpın. "
                    "Model yalnızca **uçak, otomobil, kuş, kedi, geyik, köpek, kurbağa, at, gemi ve kamyon** sınıflarını tanır.")
        with gr.Row():
            with gr.Column():
                source = gr.Image(type="pil", image_mode=None, label="Fotoğraf", sources=["upload", "webcam"])
                button = gr.Button("Sınıflandır", variant="primary")
                demo_image = Path(checkpoint).parent / "dataset_demo.png"
                if demo_image.is_file():
                    gr.Examples(examples=[[str(demo_image)]], inputs=source,
                                label="Uygulamayı dene — CIFAR-10 test örneği (kişisel fotoğraf değildir)")
            with gr.Column():
                scores = gr.Label(num_top_classes=3, label="En yüksek 3 sınıf skoru")
                preview = gr.Image(type="pil", label="Modele verilen 32×32 görüntü (büyütülmüş)", interactive=False)
                status = gr.Markdown()
        gr.Markdown("Skorlar doğruluk garantisi değildir. Birden çok nesne veya bu 10 sınıfın dışındaki bir nesne "
                    "içeren fotoğraflarda da model bu sınıflardan birini seçer. "
                    "[Proje deposu](https://github.com/SemihSan/derinogrenme/tree/main/computer_vision_odev2)")
        button.click(classify, inputs=source, outputs=[scores, preview, status], api_name="predict")
    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("results/main/best.pt"))
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error("Checkpoint yok. Önce README'deki eğitim komutunu çalıştırın veya kayıtlı best.pt dosyasını ekleyin.")
    torch.set_num_threads(4)
    build_app(args.checkpoint).launch(server_name="127.0.0.1", server_port=args.port, share=False, show_error=True)


if __name__ == "__main__":
    main()
