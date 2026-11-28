import time
from pathlib import Path

import torch

from .data import CLASSES, TURKISH, prepare_image
from .model import load_checkpoint


class Predictor:
    def __init__(self, checkpoint, device="cpu"):
        self.device = torch.device(device)
        self.checkpoint = Path(checkpoint)
        self.model, self.saved = load_checkpoint(self.checkpoint, self.device)

    @torch.inference_mode()
    def predict(self, image):
        start = time.perf_counter()
        tensor, small, _ = prepare_image(image, self.saved["normalization"])
        probabilities = self.model(tensor.to(self.device)).softmax(1)[0].cpu()
        scores, indices = probabilities.topk(3)
        top = [{"class": CLASSES[i], "label_tr": TURKISH[i], "score": float(score)}
               for score, i in zip(scores, indices.tolist())]
        return {"prediction": top[0]["class"], "top3": top,
                "scores": {f"{TURKISH[i]} ({name})": float(probabilities[i]) for i, name in enumerate(CLASSES)},
                "pipeline_ms": (time.perf_counter() - start) * 1000, "input_preview": small}
