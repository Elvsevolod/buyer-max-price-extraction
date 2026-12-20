"""Experimental CPU export from notebook 47. Keep all non-Services answers."""

import argparse
import json
from pathlib import Path

import torch

from src.data import read, save, validate
from src.neural import Reader
from src.services_selective import decide, rank
from src.train_full import DIR, FullReader


def export(rows, baseline, output):
    if output.resolve() == baseline.resolve():
        raise ValueError("Keep the control CSV separate")
    old = validate(rows, baseline)
    services = [row for row in rows if row["vertical"] == "Services"]
    config = json.loads((DIR / "ranker.json").read_text())
    params = tuple(torch.tensor(v, dtype=torch.float32) for v in config["params"])
    marked = FullReader.load_cpu().predict(services, 32)
    spans = Reader.load(Path("weights/span"), "span").predict(services)
    data = list(zip(services, marked, spans, strict=True))
    prices = decide(rank(data, params), "share", config["threshold"])
    new = old.copy()
    for row, p in zip(services, prices, strict=True):
        new[row["chat_id"]] = p
    output.parent.mkdir(exist_ok=True, parents=True)
    save(rows, [new[r["chat_id"]] for r in rows], output)
    checked = validate(rows, output)
    assert checked == new
    assert all(
        checked[r["chat_id"]] == old[r["chat_id"]]
        for r in rows
        if r["vertical"] != "Services"
    )
    print(
        "Всего",
        len(rows),
        "Services",
        len(services),
        "изменено",
        sum(new[k] != old[k] for k in old),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    output = Path("dist/deepvk47/answer.csv")
    if output.resolve() == args.input.resolve():
        parser.error("Choose a separate input")
    torch.set_num_threads(5)
    export(read(args.input), args.baseline, output)
