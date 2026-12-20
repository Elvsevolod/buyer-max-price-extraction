"""Cross-window scoring with frozen XLM-R. RuBERT scores stay unchanged."""

from collections import defaultdict
from math import exp, log

import torch

from src.neural import Reader, encode


def fold_reader(folder):
    reader = Reader.load(folder / "marked", "marked")
    # Match the saved predictions from services_cv.train_pair.
    for name, p in reader.named_parameters():
        if name.startswith(
            ("head.", *(f"encoder.encoder.layer.{i}." for i in range(8, 12)))
        ):
            with torch.no_grad():
                p.copy_(p.half().float())
    return reader


@torch.no_grad()
def collect_windows(reader, data):
    jobs = []
    windows = [[] for _ in data]
    for i, (r, _, _) in enumerate(data):
        unlabeled = {"messages": r["messages"], "vertical": r["vertical"]}
        for window in encode(unlabeled, reader.tokenizer, "marked", 192, scoring=True):
            jobs.append((i, window))
    jobs.sort(key=lambda pair: len(pair[1][0]))
    reader.eval()
    for start in range(0, len(jobs), 16):
        batch = jobs[start : start + 16]
        outputs = reader([w for i, w in batch], "cpu").numpy()
        for (i, w), z in zip(batch, outputs, strict=True):
            null = z[0].sum()
            choices = [
                (p, float(z[l, 0] + z[r, 1]), float(z[l, 0] + z[r, 1] - null))
                for l, r, p in w[1]
            ]
            windows[i].append((float(null), choices))
    return windows


def logmean(values):
    top = max(values)
    return top + log(sum(exp(x - top) for x in values) / len(values))


def aggregate(windows, mode):
    if not windows:
        return {}
    raw, local = defaultdict(list), defaultdict(list)
    for _, choices in windows:
        for price, value, diff in choices:
            raw[price].append(value)
            local[price].append(diff)
    if mode == "control":
        return {p: max(v) for p, v in local.items()}
    if mode == "average":
        return {p: logmean(v) for p, v in local.items()}
    if mode == "global":
        # Log odds of each exact string against one shared NONE.
        null = logmean([n for n, _ in windows])
        return {p: logmean(v) - null for p, v in raw.items()}
    raise ValueError(mode)
