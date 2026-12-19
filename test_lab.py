"""Быстрые проверки работают без сети. FULL_CHECK=1 включает UCI и MNIST."""
import csv
import json
import os
import unittest
from collections import Counter

import torch
from PIL import Image, ImageOps

from evaluate import test_data
from model import RESULTS, TEST, evaluate, load_model, metrics, prepare
from train import EPOCHS, split_mnist


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


class LabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(6)
        cls.network = load_model()
        cls.rows, cls.x, cls.y = test_data()
        cls.validation = json.loads((RESULTS / "validation.json").read_text())

    def test_collection(self):
        names = {row["file"] for row in self.rows}
        self.assertEqual(names, {p.name for p in (TEST / "images").glob("*.png")})
        self.assertEqual(len(names), 100)
        self.assertEqual(len({r["uci_index"] for r in self.rows}), 100)
        self.assertEqual(Counter(self.y.tolist()), {i: 10 for i in range(10)})
        self.assertEqual(len(self.x.unique(dim=0)), 100)
        self.assertEqual("".join(r["first_pass"] for r in self.rows),
                         "".join((TEST / "first_pass.txt").read_text().split()))

    def test_preprocessing(self):
        self.assertEqual(tuple(self.x.shape), (100, 1, 28, 28))
        self.assertTrue(((0 <= self.x) & (self.x <= 1)).all())
        with Image.open(TEST / "images" / "001.png") as im:
            self.assertTrue(torch.equal(prepare(im), prepare(ImageOps.invert(im))))
        for color in (0, 255):
            with self.assertRaises(ValueError):
                prepare(Image.new("L", (40, 40), color))

    def test_model(self):
        self.assertEqual(sum(p.numel() for p in self.network.parameters()), 27562)
        self.assertFalse(self.network.training)
        output = self.network(self.x[:3])
        self.assertEqual(tuple(output.shape), (3, 10))
        self.assertTrue(torch.isfinite(output).all())

    def test_known_metrics(self):
        # Один из десяти ответов ошибочен. F1 класса 0 равна 2/3, класса 1 равна 0.
        logits = torch.eye(10)
        logits[1] = logits[0]
        scores = metrics(logits, torch.arange(10))
        self.assertEqual(scores["accuracy"], 0.9)
        self.assertAlmostEqual(scores["macro_f1"], (8 + 2 / 3) / 10, places=6)
        self.assertEqual(scores["matrix"][1][0], 1)

    def test_checkpoint_selection(self):
        history = read_csv(RESULTS / "history.csv")
        self.assertEqual([int(row["epoch"]) for row in history], list(range(1, EPOCHS + 1)))
        best = min(history, key=lambda row: float(row["val_loss"]))
        self.assertEqual(int(best["epoch"]), self.validation["epoch"])
        for split in ("train", "val"):
            for key in ("accuracy", "macro_f1", "loss"):
                self.assertAlmostEqual(float(best[f"{split}_{key}"]), self.validation[split][key])

    def check_scores(self, actual, expected):
        for key in ("matrix", "n", "correct"):
            self.assertEqual(actual[key], expected[key])
        for key in ("accuracy", "macro_f1", "loss"):
            self.assertAlmostEqual(actual[key], expected[key], places=5)

    def test_external_predictions(self):
        scores, logits = evaluate(self.network, self.x, self.y)
        self.check_scores(scores, json.loads((RESULTS / "test.json").read_text()))
        predictions = read_csv(RESULTS / "predictions.csv")
        for sample, record, probs in zip(self.rows, predictions, logits.softmax(1), strict=True):
            self.assertEqual(sample["file"], record["file"])
            self.assertEqual(sample["label"], record["label"])
            self.assertEqual(int(record["prediction"]), probs.argmax().item())
            self.assertAlmostEqual(float(record["probability"]), probs.max().item(), places=5)

    @unittest.skipUnless(os.getenv("FULL_CHECK") == "1", "requires UCI archive")
    def test_source_data(self):
        from collect import sample
        for row, (idx, original, label) in zip(self.rows, sample(), strict=True):
            self.assertEqual(int(row["uci_index"]), idx)
            self.assertEqual(int(row["label"]), label)
            with Image.open(TEST / "images" / row["file"]) as saved:
                self.assertEqual(saved.tobytes(), original.tobytes())

    @unittest.skipUnless(os.getenv("FULL_CHECK") == "1", "requires MNIST")
    def test_mnist_splits_and_scores(self):
        train, val = split_mnist()
        self.assertEqual((len(train[0]), len(val[0])), (50000, 10000))
        unique = set()
        for name, split in (("train", train), ("val", val), ("test", (self.x, self.y))):
            x, y = split
            self.assertEqual(set(y.tolist()), set(range(10)))
            fingerprints = {im.tobytes() for im in (255 * x).byte().numpy()}
            self.assertEqual(len(fingerprints), len(y))
            self.assertTrue(unique.isdisjoint(fingerprints))
            unique.update(fingerprints)
            if name != "test":
                self.check_scores(evaluate(self.network, x, y)[0], self.validation[name])


if __name__ == "__main__":
    unittest.main()
