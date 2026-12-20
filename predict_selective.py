"""Reproduce the separate CPU candidate from notebook 38."""

import argparse
import json
from pathlib import Path

import torch

from predict import load_xlm
from src.data import read, save
from src.neural import Reader
from src.services_rank import vote
from src.services_selective import decide, rank

# Fitted once on the out-of-fold predictions for Services in fit.
THRESHOLD = 0.47737157476843256


def predict(rows):
    x = load_xlm(Path("weights")).predict(rows, 16)
    s = Reader.load(Path("weights/span"), "span").predict(rows)
    data = list(zip(rows, x, s, strict=True))
    result = vote(data)
    indices = [i for i, row in enumerate(rows) if row["vertical"] == "Services"]
    if indices:
        params = json.loads(Path("listwise_filtered.json").read_text())
        model = tuple(
            torch.tensor(params[k], dtype=torch.float32)
            for k in ("mean", "scale", "weight", "bias")
        )
        scores = rank([data[i] for i in indices], model)
        for i, price in zip(indices, decide(scores, "share", THRESHOLD), strict=True):
            result[i] = price
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    output = Path("dist/answer_services_selective.csv")
    if args.input.resolve() == output.resolve():
        parser.error("Choose a separate input")
    torch.set_num_threads(5)
    rows = read(args.input)
    output.parent.mkdir(exist_ok=True)
    save(rows, predict(rows), output)
    print(len(rows), "rows saved to", output)
