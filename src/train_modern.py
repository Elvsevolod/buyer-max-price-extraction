"""Fit the top layer from scratch per partition, keeping lower layers frozen."""

import argparse
import copy
import json
import random
import time

import numpy as np
import torch
from transformers import get_linear_schedule_with_warmup

from src.data import NONE, read, split
from src.modern_reader import EXPERIMENTS, ROOT, ModernReader
from src.neural import encode
from src.services_cv import partitions, runs


def examples(rows, model):
    out = []
    for r in rows:
        windows = list(encode(r, model.tokenizer, model.mode, 192))
        target = r["target"]
        if target != NONE and not any(s == target for w in windows for _, _, s in w[1]):
            continue
        for w in windows:
            labels = [(a, b) for a, b, text in w[1] if text == target]
            out.append((w, labels or [(0, 0)]))
    return out


def fit(model, items, device, seed):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model.head["out"].reset_parameters()
    model.head.train()
    opt = torch.optim.AdamW(
        [
            {"params": model.head["last"].parameters(), "lr": 6e-5},
            {"params": model.head["norm"].parameters(), "lr": 6e-5},
            {"params": model.head["out"].parameters(), "lr": 1e-3},
        ]
    )
    epochs = 3 if model.mode == "span" else 2
    size = 48
    steps = (len(items) + size - 1) // size
    schedule = get_linear_schedule_with_warmup(opt, steps // 3, epochs * steps)
    for ep in range(epochs):
        start = time.monotonic()
        rng.shuffle(items)
        items.sort(key=lambda pair: len(pair[0][0]) // 12)
        batches = [items[i : i + size] for i in range(0, len(items), size)]
        rng.shuffle(batches)
        total = 0
        for batch in batches:
            opt.zero_grad()
            logits = model([w for w, _ in batch], device)
            y = np.zeros(tuple(logits.shape), dtype=np.float32)
            for i, (_, labels) in enumerate(batch):
                for a, b in labels:
                    y[i, a, 0] += 1 / len(labels)
                    y[i, b, 1] += 1 / len(labels)
            loss = (
                -(logits.log_softmax(1) * torch.from_numpy(y).to(device)).sum(1).mean()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1.0)
            opt.step()
            schedule.step()
            total = total + loss.detach()
        assert torch.isfinite(total)
        print(
            "epoch",
            ep + 1,
            "loss",
            round(float(total) / steps, 4),
            "seconds",
            round(time.monotonic() - start, 1),
            flush=True,
        )


def generate(number, seeds=(42, 17, 73)):
    torch.set_num_threads(5)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    folder = ROOT / str(number)
    folder.mkdir(parents=True, exist_ok=True)
    other, groups = partitions()
    jobs = {
        (t, seed): folder / ("fit_" + "".join(map(str, t)) + f"_{seed}.json")
        for seed in seeds
        for t in runs()
        if seed == 42 or len(t) == 2
    }
    if 42 in seeds:
        jobs[((0, 1, 2), 42)] = folder / "fit_012_42.json"
    if all(p.is_file() for p in jobs.values()):
        return
    print(number, device, seeds, flush=True)
    model = ModernReader(number).to(device)
    initial = copy.deepcopy(model.head.state_dict())
    shared = examples(other, model)
    parts = [examples(g, model) for g in groups]
    for (train, seed), dest in jobs.items():
        if dest.exists():
            continue
        model.head.load_state_dict(initial)
        items = shared + [item for k in train for item in parts[k]]
        held = [r for k, g in enumerate(groups) if k not in train for r in g]
        if len(train) == 3:
            held = [
                r
                for r in split()[1] + read("Данные_для_кандидатов/val.csv")
                if r["vertical"] == "Services"
            ]
        seen = {r["chat_id"] for r in other} | {
            r["chat_id"] for k in train for r in groups[k]
        }
        assert seen.isdisjoint(r["chat_id"] for r in held)
        print("fit", train, seed, len(items), "windows", len(held), "held", flush=True)
        fit(model, items, device, seed)
        if len(train) == 3:
            torch.save(model.head.cpu().state_dict(), folder / "head.pt")
            model.cpu()
            model.cache.clear()
        scores = model.predict(held, 48)
        temp = dest.with_suffix(".tmp")
        temp.write_text(
            json.dumps(
                {r["chat_id"]: d for r, d in zip(held, scores, strict=True)},
                allow_nan=False,
            )
        )
        temp.replace(dest)
        print("saved", dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int, choices=EXPERIMENTS)
    parser.add_argument("--seed", type=int, nargs="+", default=[42, 17, 73])
    args = parser.parse_args()
    generate(args.number, args.seed)
