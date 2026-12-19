"""Обучение на MNIST. Независимый тест здесь не читается."""
import csv
import json
from time import perf_counter

import torch
from torchvision.datasets import MNIST

from model import BATCH, RESULTS, ROOT, SEED, WEIGHTS, build_model, evaluate

EPOCHS = 8


def split_mnist():
    ds = MNIST(ROOT / "data", train=True, download=True)
    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(SEED))
    x = ds.data[order].unsqueeze(1).float() / 255
    y = ds.targets[order]
    return (x[:50000], y[:50000]), (x[50000:], y[50000:])


def main():
    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    RESULTS.mkdir(exist_ok=True)
    train, val = split_mnist()
    model = build_model()
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()
    best = float("inf")
    with (RESULTS / "history.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch"] + [f"{s}_{k}" for s in ("train", "val")
                                     for k in ("loss", "accuracy", "macro_f1")])
        for epoch in range(1, EPOCHS + 1):
            start = perf_counter()
            model.train()
            for idx in torch.randperm(len(train[0])).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(train[0][idx]), train[1][idx])
                loss.backward()
                optimizer.step()

            # Один и тот же снимок весов, dropout отключён для обеих выборок.
            tr, _ = evaluate(model, *train)
            va, _ = evaluate(model, *val)
            writer.writerow([epoch] + [m[k] for m in (tr, va)
                                       for k in ("loss", "accuracy", "macro_f1")])
            file.flush()
            if va["loss"] < best:
                best = va["loss"]
                torch.save(model.state_dict(), WEIGHTS)
                summary = {"epoch": epoch, "train": tr, "val": va}
                (RESULTS / "validation.json").write_text(json.dumps(summary, indent=2))
            print(f"{epoch:2}  train {tr['loss']:.5f} {tr['accuracy']:.2%}  "
                  f"val {va['loss']:.5f} {va['accuracy']:.2%}  "
                  f"{perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
