"""Experimental Services model from notebook 36. Run from the project root."""

import argparse
import json
from pathlib import Path

import torch

from predict import load_xlm
from src.data import read, save
from src.neural import Reader
from src.services_listwise import predict_linear
from src.services_rank import vote


def predict(rows):
    weights = Path("weights")
    x = load_xlm(weights).predict(rows, 16)
    s = Reader.load(weights / "span", "span").predict(rows)
    data = list(zip(rows, x, s, strict=True))
    result = vote(data)
    indices = [i for i, r in enumerate(rows) if r["vertical"] == "Services"]
    if indices:
        params = json.loads(Path("listwise_filtered.json").read_text())
        model = tuple(
            torch.tensor(params[k], dtype=torch.float32)
            for k in ("mean", "scale", "weight", "bias")
        )
        ranked = predict_linear([data[i] for i in indices], model)["Свободный"]
        for i, p in zip(indices, ranked, strict=True):
            result[i] = p
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    output = Path("dist/answer_services_listwise_filtered.csv")
    if args.input.resolve() == output.resolve():
        parser.error("Choose a separate input")
    torch.set_num_threads(5)
    test = read(args.input)
    output.parent.mkdir(exist_ok=True)
    save(test, predict(test), output)
    print(len(test), "rows saved to", output)
