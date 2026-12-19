"""Воспроизведение отбора, листа для разметки и сверки с UCI."""
import argparse
import csv
import hashlib
import random
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
from unlzw3 import unlzw

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TEST = ROOT / "test_set"
URL = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
DIGEST = "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"


def sample():
    DATA.mkdir(exist_ok=True)
    archive = DATA / "uci.zip"
    if not archive.exists():
        urlretrieve(URL, archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Изменился архив UCI")
    with ZipFile(archive) as z:
        lines = unlzw(z.read("optdigits-orig.windep.Z")).decode("ascii").splitlines()
    rows = lines[-1797 * 33:]
    groups = [[] for _ in range(10)]
    for i in range(1797):
        block = rows[33 * i:33 * (i + 1)]
        label = int(block[-1])
        values = np.frombuffer("".join(block[:-1]).encode(), dtype=np.uint8) - 48
        if values.max() > 1:
            raise ValueError("Неверный формат UCI")
        image = Image.fromarray(values.reshape(32, 32) * 255)
        groups[label].append((i, image, label))
    rng = random.Random(42)
    selected = [item for group in groups for item in rng.sample(group, 10)]
    rng.shuffle(selected)
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheet", action="store_true", help="только лист без меток")
    args = parser.parse_args()
    selected = sample()
    sheet = Image.new("L", (800, 880), 245)
    draw = ImageDraw.Draw(sheet)
    for i, (_, image, _) in enumerate(selected):
        x, y = 80 * (i % 10), 88 * (i // 10)
        sheet.paste(image.resize((64, 64), Image.Resampling.NEAREST), (x + 8, y + 3))
        draw.text((x + 30, y + 68), f"{i + 1:03}", fill=0)
    sheet.save(DATA / "sheet.png")
    if args.sheet:
        return

    first = "".join((TEST / "first_pass.txt").read_text().split())
    if len(first) != len(selected) or not first.isdigit():
        raise ValueError("Ожидается по одной метке для каждой цифры")
    (TEST / "images").mkdir(exist_ok=True)
    with (TEST / "labels.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "uci_index", "first_pass", "label"])
        for i, (index, image, label) in enumerate(selected):
            name = f"{i + 1:03}.png"
            image.save(TEST / "images" / name)
            if int(first[i]) != label:
                print(f"{name}: {first[i]} -> UCI {label}")
            writer.writerow([name, index, first[i], label])


if __name__ == "__main__":
    main()
