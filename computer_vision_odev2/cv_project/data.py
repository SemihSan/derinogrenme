import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms


CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
TURKISH = ["Uçak", "Otomobil", "Kuş", "Kedi", "Geyik", "Köpek", "Kurbağa", "At", "Gemi", "Kamyon"]


def split_indices(targets, seed=42, validation_per_class=500):
    targets = np.asarray(targets)
    generator = np.random.default_rng(seed)
    train, val = [], []
    for label in range(10):
        indices = generator.permutation(np.flatnonzero(targets == label))
        if not 0 < validation_per_class < len(indices):
            raise ValueError("Her sınıfta train ve validation örneği kalmalı.")
        val.extend(indices[:validation_per_class])
        train.extend(indices[validation_per_class:])
    return generator.permutation(train), generator.permutation(val)


def train_statistics(images, train_indices):
    # float64 toplama; yüzlerce MB float64 ara tensör oluşturmadan parça parça hesap.
    sums, squares, count = np.zeros(3), np.zeros(3), 0
    for start in range(0, len(train_indices), 1000):
        pixels = images[train_indices[start:start + 1000]].astype(np.float64) / 255
        sums += pixels.sum(axis=(0, 1, 2))
        squares += np.square(pixels).sum(axis=(0, 1, 2))
        count += np.prod(pixels.shape[:3])
    mean = sums / count
    std = np.sqrt(np.maximum(squares / count - mean ** 2, 1e-12))
    return {"mean": mean.tolist(), "std": std.tolist()}


def image_transform(normalization, augment=False):
    operations = []
    if augment:
        operations += [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    operations += [transforms.ToTensor(), transforms.Normalize(normalization["mean"], normalization["std"])]
    return transforms.Compose(operations)


class ImageDataset(Dataset):
    def __init__(self, images, targets, indices, normalization, augment=False):
        # Yalnızca bu split'in görüntüleri saklanır; worker kopyaları küçük tutulur.
        self.images = images[indices]
        self.targets = np.asarray(targets)[indices]
        self.transform = image_transform(normalization, augment)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.transform(Image.fromarray(self.images[index])), int(self.targets[index])


def prepare_image(image, normalization):
    """Fotoğraf ve uygulama aynı RGB/resize/normalize hattını kullanır."""
    if image is None:
        raise ValueError("Önce bir görüntü yükleyin.")
    image = ImageOps.exif_transpose(image)
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, "white")
    background.alpha_composite(rgba)
    original = background.convert("RGB")
    small = original.resize((32, 32), Image.Resampling.BILINEAR)
    return image_transform(normalization)(small).unsqueeze(0), small, original
