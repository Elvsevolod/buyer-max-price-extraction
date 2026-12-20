"""Experiment 47. Fine-tune the complete deepvk reader, including embeddings."""

import argparse
import copy
import json
import random
import time

import torch
from transformers import get_linear_schedule_with_warmup

from src.data import read, split
from src.modern_reader import ROOT, ModernReader

DIR = ROOT / "47"


class FullReader(ModernReader):
    def __init__(self, *, config_dir=None):
        super().__init__(44, config_dir=config_dir)
        self.encoder.requires_grad_(True)

    def features(self, windows, device):
        length = max(len(w[0]) for w in windows)
        pad = self.tokenizer.pad_token_id
        ids = torch.tensor(
            [w[0] + [pad] * (length - len(w[0])) for w in windows], device=device
        )
        return self.encoder(ids, attention_mask=ids.ne(pad)).last_hidden_state

    @classmethod
    def load_cpu(cls, folder=DIR, *, config_dir=None):
        model = cls(config_dir=config_dir)
        model.load_state_dict(
            torch.load(folder / "full.pt", map_location="cpu", weights_only=True)
        )
        return model.eval()


def loss_for(model, batch, device):
    logits = model([w for w, _ in batch], device)
    y = torch.zeros(logits.shape)
    for i, (_, labels) in enumerate(batch):
        for a, b in labels:
            y[i, a, 0] += 1 / len(labels)
            y[i, b, 1] += 1 / len(labels)
    return -(logits.log_softmax(1) * y.to(device)).sum() / 2


def fit(model, items, device, seed):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model.head["out"].reset_parameters()
    model.train()
    opt = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 2e-5},
            {"params": model.head["last"].parameters(), "lr": 6e-5},
            {"params": model.head["norm"].parameters(), "lr": 6e-5},
            {"params": model.head["out"].parameters(), "lr": 1e-3},
        ]
    )
    steps = (len(items) + 47) // 48
    schedule = get_linear_schedule_with_warmup(opt, steps // 3, 2 * steps)
    history = []
    for epoch in range(2):
        start = time.monotonic()
        rng.shuffle(items)
        items.sort(key=lambda pair: len(pair[0][0]) // 12)
        batches = [items[i : i + 48] for i in range(0, len(items), 48)]
        rng.shuffle(batches)
        total = 0
        for step, batch in enumerate(batches):
            opt.zero_grad()
            length = max(len(w[0]) for w, _ in batch)
            size = 48 if length <= 84 else 24 if length <= 140 else 12
            for i in range(0, len(batch), size):
                loss = loss_for(model, batch[i : i + size], device) / len(batch)
                loss.backward()
                total = total + loss.detach()
            if step == 0:
                assert all(p.grad is not None for p in model.parameters())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
            if (step + 1) % 50 == 0:
                print(
                    epoch + 1,
                    step + 1,
                    steps,
                    round(float(total) / (step + 1), 4),
                    round(time.monotonic() - start),
                    flush=True,
                )
        assert torch.isfinite(total)
        history.append(float(total) / steps)
        print(
            "epoch",
            epoch + 1,
            history[-1],
            "seconds",
            round(time.monotonic() - start),
            flush=True,
        )
    return history


def generate(seeds=(42, 17, 73)):
    from src.services_cv import partitions, runs
    from src.train_modern import examples

    torch.set_num_threads(5)
    DIR.mkdir(exist_ok=True, parents=True)
    jobs = [(t, s) for s in seeds for t in runs() if s == 42 or len(t) == 2]
    if 42 in seeds:
        jobs.insert(0, ((0, 1, 2), 42))
    jobs = [
        (t, s, DIR / ("fit_" + "".join(map(str, t)) + f"_{s}.json")) for t, s in jobs
    ]
    if all(p.exists() for _, _, p in jobs):
        return
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = FullReader()
    initial = copy.deepcopy(model.state_dict())
    other, groups = partitions()
    shared = examples(other, model)
    parts = [examples(g, model) for g in groups]
    for train, seed, dest in jobs:
        if dest.exists():
            continue
        model.to(device)
        model.load_state_dict(initial)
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
        print("fit", train, seed, device, len(items), len(held), flush=True)
        history = fit(model, items, device, seed)
        if len(train) == 3:
            model.cpu()
            torch.save(model.state_dict(), DIR / "full.pt")
        scores = model.predict(held, 32)
        dest.with_suffix(".loss").write_text(json.dumps(history))
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {r["chat_id"]: d for r, d in zip(held, scores, strict=True)},
                allow_nan=False,
            )
        )
        tmp.replace(dest)
        print("saved", dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, nargs="+", default=[42, 17, 73])
    generate(parser.parse_args().seed)
