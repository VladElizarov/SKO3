"""Сеть, метрики и предобработка одиночной цифры."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
WEIGHTS = RESULTS / "best.pt"
TEST = ROOT / "test_set"
BATCH = 256
SEED = 42


def build_model():
    return nn.Sequential(
        nn.Conv2d(1, 8, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(16 * 5 * 5, 64), nn.ReLU(),
        nn.Dropout(0.3), nn.Linear(64, 10),
    )


def load_model():
    model = build_model()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.eval()


def prepare(image):
    """Масштабирование по длинной стороне и центрирование по массе штрихов."""
    image = ImageOps.grayscale(image)
    pixels = np.asarray(image)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    if np.median(border) > 127:
        image = ImageOps.invert(image)
    image = image.point(lambda value: value if value > 40 else 0)
    box = image.getbbox()
    if not box or pixels.min() == pixels.max():
        raise ValueError("На изображении нет цифры")
    image = image.crop(box)
    scale = 20 / max(image.size)
    size = tuple(max(1, round(d * scale)) for d in image.size)
    image = image.resize(size, Image.Resampling.LANCZOS)
    mass = np.asarray(image, dtype=float)
    y, x = np.indices(mass.shape)
    if mass.sum() == 0:
        raise ValueError("Слишком тонкие штрихи")
    offset = tuple(round(13.5 - np.average(axis, weights=mass)) for axis in (x, y))
    canvas = Image.new("L", (28, 28))
    canvas.paste(image, offset)
    return torch.from_numpy(np.array(canvas)).unsqueeze(0).float() / 255


def metrics(logits, labels):
    pred = logits.argmax(1)
    cm = torch.bincount(10 * labels + pred, minlength=100).reshape(10, 10)
    # Суммы по строкам и столбцам дают 2TP + FN + FP в знаменателе.
    f1 = 2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp_min(1)
    return {
        "n": len(labels),
        "correct": cm.diag().sum().item(),
        "accuracy": cm.diag().sum().item() / len(labels),
        "macro_f1": f1.mean().item(),
        "loss": nn.functional.cross_entropy(logits, labels).item(),
        "matrix": cm.tolist(),
    }


@torch.inference_mode()
def evaluate(model, images, labels):
    model.eval()
    logits = torch.cat([model(x) for x in images.split(BATCH)])
    return metrics(logits, labels), logits
