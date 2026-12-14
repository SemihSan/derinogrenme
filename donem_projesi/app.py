"""Offline inference UI for the BizPilot support routing prototype."""
import argparse
import time
from pathlib import Path

import gradio as gr
import torch

from router import classify, load_router

DEMO = ["Can I pay with a debit card?", "Where is my refund?", "I forgot my account password.",
        "How do I change my shipping address?", "I need help with something that happened yesterday."]


def build_app(checkpoint):
    torch.set_num_threads(4)
    model, saved = load_router(checkpoint)

    def predict(message):
        if not message or len(message) > 1000:
            raise gr.Error("1–1000 karakter arasında İngilizce bir mesaj gir.")
        try:
            start = time.perf_counter()
            result = classify(model, saved, message)
        except ValueError as error:
            raise gr.Error(str(error)) from error
        elapsed = (time.perf_counter() - start) * 1000
        route = result["route"]
        decision = "İnsan incelemesi" if route == "human_review" else f"Bilgi bölümü · `{route}`"
        summary = f"### {decision}\nEn olası niyet **`{result['intent']}`** · İşlem süresi **{elapsed:.1f} ms**"
        decision_data = {"intent": result["intent"], "review_required": not result["accepted"],
                         "retrieval_filter": {"category": route.upper()} if result["accepted"] else None}
        return summary, {row["intent"]: row["score"] for row in result["top3"]}, decision_data

    with gr.Blocks(title="BizPilot Niyet Yönlendirici", analytics_enabled=False) as demo:
        gr.Markdown("# BizPilot Niyet Yönlendirici\nİngilizce bir müşteri mesajı gir. Model niyeti ve ilgili bilgi bölümünü gösterir.")
        with gr.Row():
            with gr.Column():
                message = gr.Textbox(label="Müşteri mesajı", lines=4, placeholder="Where is my refund?")
                submit = gr.Button("Yönlendir", variant="primary")
                gr.Examples([[example] for example in DEMO], inputs=[message], label="Demo mesajları")
            with gr.Column():
                summary = gr.Markdown()
                scores = gr.Label(label="İlk üç niyet skoru", num_top_classes=3)
                payload = gr.JSON(label="BizPilot için yönlendirme çıktısı")
        gr.Markdown(f"İnsan incelemesi için skor eşiği **{saved['threshold']:.0%}**. Skorlar modelin sınıf puanlarıdır.")
        submit.click(predict, [message], [summary, scores, payload], api_name="route")
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("results/router.pt"))
    parser.add_argument("--port", type=int, default=7862)
    args = parser.parse_args()
    build_app(args.checkpoint).launch(server_name="127.0.0.1", server_port=args.port, share=False)
