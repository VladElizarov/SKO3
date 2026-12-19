"""Строит иллюстрации для отчёта из сохранённых результатов."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from PIL import Image

from model import RESULTS, TEST

INK, TEAL, ORANGE = "#162e4a", "#007667", "#ba4519"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.titleweight": "bold"})


def save(fig, name):
    fig.savefig(RESULTS / name, dpi=145, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def history():
    data = np.genfromtxt(RESULTS / "history.csv", delimiter=",", names=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for ax, metric, title, scale in zip(axes, ["loss", "accuracy"],
                                        ["Кросс-энтропия", "Доля верных ответов, %"], [1, 100]):
        for key, name, color, style in [("train", "Обучение", INK, "o-"),
                                        ("val", "Валидация", ORANGE, "s--")]:
            ax.plot(data["epoch"], scale * data[f"{key}_{metric}"], style,
                    color=color, label=name, lw=2, ms=5)
        ax.set(title=title, xlabel="Эпоха", xticks=data["epoch"])
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce4ec")
        ax.legend(frameon=False)
    save(fig, "history.png")


def matrices():
    val = json.loads((RESULTS / "validation.json").read_text())["val"]
    test = json.loads((RESULTS / "test.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3), layout="constrained")
    palette = LinearSegmentedColormap.from_list("green", ["#edf3f7", TEAL])
    for ax, metrics, title in zip(axes, (val, test), ("Валидация MNIST", "Тест UCI")):
        m = np.array(metrics["matrix"])
        share = m / m.sum(1, keepdims=True)
        ax.imshow(share, vmin=0, vmax=1, cmap=palette)
        ax.set(xticks=range(10), yticks=range(10), xlabel="Ответ сети", ylabel="Верная метка")
        ax.set_title(title, pad=12)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        for i, j in zip(*m.nonzero()):
            color = "white" if share[i, j] > 0.5 else (INK if i == j else ORANGE)
            ax.text(j, i, str(m[i, j]), color=color, ha="center", va="center",
                    fontsize=10, weight="bold" if i == j else "normal")
    save(fig, "matrices.png")


def gallery():
    with (RESULTS / "predictions.csv").open() as file:
        rows = list(csv.DictReader(file))
    fig, axes = plt.subplots(10, 10, figsize=(10, 12))
    fig.subplots_adjust(hspace=0.65, wspace=0.12)
    for ax, row in zip(axes.flat, rows):
        with Image.open(TEST / "images" / row["file"]) as image:
            ax.imshow(image, cmap="gray", interpolation="nearest")
        ax.axis("off")
        label, prediction = row["label"], row["prediction"]
        correct = label == prediction
        ax.text(0.5, -0.08, label if correct else f"{label} → {prediction}",
                ha="center", va="top", transform=ax.transAxes,
                color=TEAL if correct else ORANGE, weight="bold")
    save(fig, "gallery.png")


if __name__ == "__main__":
    history()
    matrices()
    gallery()
