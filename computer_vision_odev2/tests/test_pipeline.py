import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cv_project.data import prepare_image, split_indices, train_statistics
from cv_project.metrics import classification_metrics
from cv_project.model import build_model
from evaluate_photos import read_photo_labels


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_stratified_split_is_disjoint_complete_and_reproducible(self):
        labels = np.repeat(np.arange(10), 20)
        train, val = split_indices(labels, 42, validation_per_class=4)
        self.assertEqual(set(train) & set(val), set())
        self.assertEqual(sorted(np.r_[train, val]), list(range(200)))
        np.testing.assert_array_equal(np.bincount(labels[val]), np.full(10, 4))
        np.testing.assert_array_equal(val, split_indices(labels, 42, 4)[1])

    def test_normalization_uses_only_train(self):
        images = np.zeros((3, 2, 2, 3), dtype=np.uint8)
        images[1] = 128
        images[2] = 255
        first = train_statistics(images, np.array([0, 1]))
        images[2] = 37
        second = train_statistics(images, np.array([0, 1]))
        self.assertEqual(first, second)
        np.testing.assert_allclose(first["mean"], [64 / 255] * 3)
        np.testing.assert_allclose(first["std"], [64 / 255] * 3)

    def test_metrics_known_confusion_and_missing_class(self):
        metrics = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], num_classes=3)
        self.assertEqual(metrics["accuracy"], 0.75)
        self.assertEqual(metrics["confusion_matrix"], [[1, 1, 0], [0, 2, 0], [0, 0, 0]])
        self.assertAlmostEqual(metrics["macro_precision"], (1 + 2 / 3) / 3)
        self.assertAlmostEqual(metrics["macro_recall"], (0.5 + 1) / 3)
        self.assertAlmostEqual(metrics["macro_f1"], (2 / 3 + 0.8) / 3)
        self.assertEqual(metrics["per_class"][2]["f1"], 0)

    def test_resnet_output_and_gradients(self):
        torch.manual_seed(42)
        model = build_model()
        self.assertEqual(model.conv1.kernel_size, (3, 3))
        self.assertEqual(model.conv1.stride, (1, 1))
        output = model(torch.randn(2, 3, 32, 32))
        self.assertEqual(output.shape, (2, 10))
        torch.nn.functional.cross_entropy(output, torch.tensor([1, 2])).backward()
        self.assertTrue(torch.isfinite(model.conv1.weight.grad).all())
        self.assertGreater(model.conv1.weight.grad.abs().sum().item(), 0)

    def test_photo_transform_rgb_alpha_and_normalization(self):
        image = Image.new("RGBA", (80, 60), (0, 0, 0, 0))
        tensor, small, original = prepare_image(image, {"mean": [0.5] * 3, "std": [0.5] * 3})
        self.assertEqual(tuple(tensor.shape), (1, 3, 32, 32))
        self.assertEqual(small.size, (32, 32))
        self.assertEqual(original.mode, "RGB")
        self.assertTrue(torch.equal(tensor, torch.ones_like(tensor)))
        with self.assertRaises(ValueError):
            prepare_image(None, {})

    def test_real_photo_manifest_requires_five_distinct_inputs(self):
        # Sentetik görseller yalnızca dosya doğrulama testidir; teslimin gerçek fotoğrafları değildir.
        with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix=".test-") as directory:
            root = Path(directory)
            for i in range(5):
                Image.new("RGB", (16, 16), (i * 20, 0, 0)).save(root / f"{i}.png")
            manifest = root / "labels.csv"
            rows = [[f"{i}.png", "cat"] for i in range(5)]
            with manifest.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerows([["file", "label"], *rows])
            self.assertEqual(len(read_photo_labels(manifest)), 5)
            (root / "4.png").write_bytes((root / "0.png").read_bytes())
            with self.assertRaises(ValueError):
                read_photo_labels(manifest)
            with manifest.open("w", encoding="utf-8", newline="") as file:
                csv.writer(file).writerows([["file", "label"], *rows[:4]])
            with self.assertRaises(ValueError):
                read_photo_labels(manifest)


if __name__ == "__main__":
    unittest.main()
