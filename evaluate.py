"""Проверка сохранённой сети на независимых изображениях UCI."""
import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image

from model import RESULTS, TEST, evaluate, load_model, prepare


def test_data():
    with (TEST / "labels.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    images = []
    for row in rows:
        with Image.open(TEST / "images" / row["file"]) as image:
            images.append(prepare(image))
    labels = torch.tensor([int(row["label"]) for row in rows])
    return rows, torch.stack(images), labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, help="PNG или JPEG с одной цифрой")
    args = parser.parse_args()
    model = load_model()
    if args.image:
        with Image.open(args.image) as image, torch.inference_mode():
            p = model(prepare(image).unsqueeze(0)).softmax(1)[0]
        print(f"Digit: {p.argmax().item()}, softmax: {p.max():.2%}")
        return
    rows, x, y = test_data()
    scores, logits = evaluate(model, x, y)
    (RESULTS / "test.json").write_text(json.dumps(scores, indent=2))
    with (RESULTS / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "label", "prediction", "probability"])
        for row, probs in zip(rows, logits.softmax(1)):
            writer.writerow([row["file"], row["label"], probs.argmax().item(),
                             probs.max().item()])
    for name in ("correct", "n", "accuracy", "macro_f1", "loss"):
        print(f"{name}: {scores[name]}")


if __name__ == "__main__":
    main()
