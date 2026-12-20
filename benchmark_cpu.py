"""Warm CPU inference by vertical. Does not read labels or write predictions."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from predict import load_xlm
from src.data import read, validate
from src.neural import Reader
from src.services_listwise import predict_linear
from src.services_rank import vote
from src.services_selective import decide, rank


def load_pair(name):
    folder = Path("dist/plain_weights" if name == "plain" else "weights")
    span = Reader.load(folder / "span", "span")
    if name == "47":
        from src.train_full import DIR, FullReader

        marked = FullReader.load_cpu()
        cfg = json.loads((DIR / "ranker.json").read_text())
        params = tuple(torch.tensor(v, dtype=torch.float32) for v in cfg["params"])
    else:
        marked = load_xlm(folder)
        if name == "36":
            cfg = json.loads(Path("listwise_filtered.json").read_text())
            params = tuple(
                torch.tensor(cfg[k], dtype=torch.float32)
                for k in ("mean", "scale", "weight", "bias")
            )

    def predict(rows):
        x = marked.predict(rows, 32 if name == "47" else 16)
        s = span.predict(rows, 32)
        data = list(zip(rows, x, s, strict=True))
        if name == "47":
            return decide(rank(data, params), "share", cfg["threshold"])
        if name == "36":
            return predict_linear(data, params)["Свободный"]
        return vote(data)

    return predict


def measure(name, rows, gold):
    model = load_pair(name)
    model(rows[:16])
    for r in rows[:10]:
        model([r])
    times = []
    single = []
    for r in rows:
        start = perf_counter()
        single.extend(model([r]))
        times.append(1000 * (perf_counter() - start))
    start = perf_counter()
    batch = model(rows)
    elapsed = perf_counter() - start
    p50, p95 = np.percentile(times, [50, 95])
    print(
        f"{name} n={len(rows)} p50={p50:.2f}ms p95={p95:.2f}ms batch={elapsed:.2f}s rate={len(rows) / elapsed:.1f}/s differences={sum(a != b for a, b in zip(single, batch, strict=True))}",
        flush=True,
    )
    if gold:
        assert batch == [gold[r["chat_id"]] for r in rows]
        print("CSV matches", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["pair", "plain", "36", "47", "other"],
        default=["pair", "36"],
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(5)
    rows = read(args.input)
    paths = {
        "pair": "answer.csv",
        "plain": "dist/answer_services_plain.csv",
        "36": "dist/stepik/answer.csv",
        "47": "dist/deepvk47/answer.csv",
        "other": "dist/deepvk47/answer.csv",
    }
    for mode in args.models:
        group = [r for r in rows if (r["vertical"] == "Services") != (mode == "other")]
        gold = validate(rows, paths[mode]) if args.verify else None
        measure("pair" if mode == "other" else mode, group, gold)
