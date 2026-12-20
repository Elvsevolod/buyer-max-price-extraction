"""Analysis of price selection and abstention on frozen Services predictions."""

from itertools import groupby
from typing import NamedTuple

import torch

from src.data import NONE
from src.ensemble import select
from src.services_listwise import design, fit_linear, pack


def conflict(case):
    """Notebook 36. Apply only to the training part of each split."""
    row, x, s = case
    price = select(x, 2)
    return price != NONE and price == select(s, 1) and price != row["target"]


def fit_filtered(train):
    return fit_linear([case for case in train if not conflict(case)])


class Ranking(NamedTuple):
    prices: tuple[str, ...]
    best: str
    margin: float
    share: float


def rank_lists(lists, logits):
    """Keep the best price even when NONE wins. Column zero represents NONE."""
    probabilities = torch.softmax(logits.double(), dim=1).tolist()
    result = []
    for options, row, probs in zip(lists, logits.tolist(), probabilities, strict=True):
        if len(options) == 1:
            result.append(Ranking((), NONE, -float("inf"), 0.0))
            continue
        j = max(range(1, len(options)), key=row.__getitem__)
        result.append(
            Ranking(tuple(options[1:]), options[j], row[j] - row[0], probs[j])
        )
    return result


def rank(data, params, vectors=None):
    lists, links, x = design(data)
    mean, scale, w, b = params
    x = (x - mean) / scale
    if vectors is not None:
        x = torch.cat([x, vectors], dim=1)
    return rank_lists(lists, pack(lists, links, x @ w + b))


def decide(ranked, by="margin", threshold=0.0):
    return [r.best if getattr(r, by) > threshold else NONE for r in ranked]


def top_k(ranked, k, by="margin"):
    """Equal coverage within one fold. Stable sort preserves input order on ties."""
    indices = [i for i, r in enumerate(ranked) if r.prices]
    if not 0 <= k <= len(indices):
        raise ValueError("Invalid number of non-empty answers")
    indices.sort(key=lambda i: getattr(ranked[i], by), reverse=True)
    result = [NONE] * len(ranked)
    for i in indices[:k]:
        result[i] = ranked[i].best
    return result


def best_threshold(data, ranked, by):
    """Choose a strict cutoff on inner predictions only, keeping score ties intact."""
    truth = [row["target"] for row, _, _ in data]
    total = sum(t != NONE for t in truth)
    if not total:
        raise ValueError("Calibration requires positive examples")
    pairs = [(r, t) for r, t in zip(ranked, truth, strict=True) if r.prices]

    def key(pair):
        return getattr(pair[0], by)

    # Initially abstain everywhere. Accept one whole group of equal scores at a time.
    groups = [
        (value, list(items))
        for value, items in groupby(sorted(pairs, key=key, reverse=True), key)
    ]
    changed = sum(r.margin > 0 for r, _ in pairs)
    best = (0.0, -changed)
    cutoff = float("inf")
    issued = exact = 0
    for i, (value, items) in enumerate(groups):
        for r, t in items:
            issued += 1
            exact += r.best == t
            changed += -1 if r.margin > 0 else 1
        objective = (2 * exact / (issued + total), -changed)
        if objective > best:
            best = objective
            lower = groups[i + 1][0] if i + 1 < len(groups) else -float("inf")
            cutoff = (value + lower) / 2
            if cutoff == value:
                cutoff = lower
    return cutoff


def counts(data, pred):
    """Return P, T, C in the order used in the task statement."""
    truth = [row["target"] for row, _, _ in data]
    return (
        sum(p != NONE for p in pred),
        sum(t != NONE for t in truth),
        sum(p == t != NONE for p, t in zip(pred, truth, strict=True)),
    )


def changes(data, old, new):
    """Added, removed, replaced, exact prices gained/lost, true NONE gained/lost."""
    diff = [
        (row["target"], a, b)
        for (row, _, _), a, b in zip(data, old, new, strict=True)
        if a != b
    ]
    return (
        sum(a == NONE for t, a, b in diff),
        sum(b == NONE for t, a, b in diff),
        sum(NONE not in (a, b) for t, a, b in diff),
        sum(b == t != NONE for t, a, b in diff),
        sum(a == t != NONE for t, a, b in diff),
        sum(b == t == NONE for t, a, b in diff),
        sum(a == t == NONE for t, a, b in diff),
    )
