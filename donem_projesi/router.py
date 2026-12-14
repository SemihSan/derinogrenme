"""Training and demo share the same text encoding and GRU architecture."""
import re
import unicodedata
from collections import Counter

import torch
from torch import nn

MAX_TOKENS = 40
TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|<slot>|<number>")


def tokenize(text):
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    text = re.sub(r"\{\{[^{}]+\}\}", " <slot> ", text)
    text = re.sub(r"\d+", " <number> ", text)
    return TOKEN.findall(text)


def vocabulary(texts):
    counts = Counter(token for text in texts for token in tokenize(text))
    words = sorted(word for word, count in counts.items() if count >= 2)
    return {word: i for i, word in enumerate(["<pad>", "<unk>", *words])}


def encode(texts, vocab):
    encoded = torch.zeros((len(texts), MAX_TOKENS), dtype=torch.long)
    for i, text in enumerate(texts):
        tokens = [vocab.get(word, 1) for word in tokenize(text)[:MAX_TOKENS]] or [1]
        encoded[i, :len(tokens)] = torch.tensor(tokens)
    return encoded


class IntentGRU(nn.Module):
    def __init__(self, vocab_size, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 96, padding_idx=0)
        self.gru = nn.GRU(96, 96, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.25)
        self.output = nn.Linear(192, num_classes)

    def forward(self, tokens):
        embedded = self.embedding(tokens)
        hidden, _ = self.gru(embedded)
        # The train and inference sequences have identical padding. Mask pads before pooling.
        mask = tokens.ne(0).unsqueeze(-1)
        pooled = hidden.masked_fill(~mask, float("-inf")).max(dim=1).values
        return self.output(self.dropout(pooled))


def load_router(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = IntentGRU(len(saved["vocab"]), len(saved["classes"]))
    model.load_state_dict(saved["weights"])
    return model.eval(), saved


@torch.inference_mode()
def classify(model, saved, message):
    if not tokenize(message):
        raise ValueError("İngilizce bir müşteri mesajı gir.")
    scores = model(encode([message], saved["vocab"])).softmax(1)[0]
    values, indices = scores.topk(3)
    top = [{"intent": saved["classes"][int(index)], "score": float(value)}
           for value, index in zip(values, indices)]
    intent = top[0]["intent"]
    abstain = top[0]["score"] < saved["threshold"]
    return {"intent": intent, "accepted": not abstain, "top3": top,
            "route": saved["routes"][intent].lower() if not abstain else "human_review"}
