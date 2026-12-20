"""CPU export for notebook 47, with a separate path for local retraining."""

import argparse
import json
from pathlib import Path

import torch

from fetch_release import ROOT, digest, prepare
from predict import load_xlm, predict_pair
from src.data import read, save, validate
from src.neural import Reader
from src.services_selective import decide, rank
from src.train_full import DIR, FullReader


def export(rows, baseline, output):
    if baseline is not None and output.resolve() == baseline.resolve():
        raise ValueError("Keep the control CSV separate")
    if baseline is None:
        prepare()
        folder = ROOT
        config_dir = ROOT / "vk"
    else:
        folder = DIR
        config_dir = None
    span = Reader.load(Path("weights/span"), "span")
    if baseline is None:
        other = [r for r in rows if r["vertical"] != "Services"]
        prices = predict_pair(other, load_xlm(Path("weights")), span)
        old = {r["chat_id"]: p for r, p in zip(other, prices, strict=True)}
    else:
        old = validate(rows, baseline)
    services = [row for row in rows if row["vertical"] == "Services"]
    config = json.loads((folder / "ranker.json").read_text())
    params = tuple(torch.tensor(v, dtype=torch.float32) for v in config["params"])
    marked = FullReader.load_cpu(folder, config_dir=config_dir).predict(services, 32)
    spans = span.predict(services)
    data = list(zip(services, marked, spans, strict=True))
    prices = decide(rank(data, params), "share", config["threshold"]) if data else []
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
    print("Всего", len(rows), "Services", len(services), "файл", output)
    if baseline is not None:
        print("Изменено", sum(new[k] != old[k] for k in old))
    print("SHA-256", digest(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--baseline", type=Path, help="Use locally retrained weights and a control CSV"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path("dist/deepvk47/answer.csv")
    if output.resolve() == args.input.resolve():
        parser.error("Choose a separate input")
    torch.set_num_threads(5)
    export(read(args.input), args.baseline, output)
