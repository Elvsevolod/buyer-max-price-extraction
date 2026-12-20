"""One categorical distribution per dialogue, with NONE as its reference logit."""

import torch
from torch.nn import functional as F

from src.data import NONE
from src.services_rank import context, evidence, shortlist, vote


def choices(row, x, s, full=False):
    if not full:
        return shortlist(row, x, s)
    return [
        p
        for p in dict.fromkeys([*x, *s])
        if p
        and p == p.strip()
        and p != NONE
        and any(not m["side"] and p in m["text"] for m in row["messages"])
    ]


def design(data, full=False):
    """Reuse the 21 predictors from notebook 14, without reading any labels."""
    lists = []
    links = []
    values = []
    for i, (r, x, s) in enumerate(data):
        prices = choices(r, x, s, full)
        lists.append([NONE, *prices])
        for j, p in enumerate(prices, 1):
            left, right = evidence(x, p, 0), evidence(s, p, -1)
            values.append(
                left
                + right
                + [len(prices), left[2] + right[2], left[3] == right[3] == 1]
                + context(r, p)
            )
            links.append((i, j))
    return lists, links, torch.tensor(values, dtype=torch.float32).reshape(-1, 21)


def targets(data, lists):
    # A missing gold is a retrieval failure, not a negative dialogue.
    return torch.tensor(
        [
            options.index(r["target"]) if r["target"] in options else -100
            for (r, _, _), options in zip(data, lists, strict=True)
        ]
    )


def pack(lists, links, scores):
    z = scores.new_full((len(lists), max(map(len, lists))), -1e4)
    z[:, 0] = 0
    if links:
        i, j = zip(*links)
        z[list(i), list(j)] = scores
    return z


def fit_linear(data, full=False, vectors=None, *, sample_weights=None):
    """Optional dialogue weights affect only the loss, never feature scaling."""
    lists, links, x = design(data, full)
    y = targets(data, lists)
    if sample_weights is not None and sample_weights.shape != y.shape:
        raise ValueError("Expected one weight per dialogue")
    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(1e-6)
    x = (x - mean) / scale
    if vectors is not None:
        x = torch.cat([x, vectors], dim=1)
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    i, j = torch.tensor(links).T
    z0 = x.new_full((len(lists), max(map(len, lists))), -1e4)
    z0[:, 0] = 0
    for _ in range(300):
        opt.zero_grad()
        z = z0.clone()
        z[i, j] = x @ w + b
        if sample_weights is None:
            data_loss = F.cross_entropy(z, y, reduction="sum")
        else:
            per_dialogue = F.cross_entropy(z, y, reduction="none", ignore_index=-100)
            data_loss = (per_dialogue * sample_weights).sum()
        loss = data_loss + 5 * w.square().sum()
        loss.backward()
        opt.step()
    return mean, scale, w.detach(), b.detach()


def predict_linear(data, params, full=False, vectors=None):
    lists, links, x = design(data, full)
    mean, scale, w, b = params
    x = (x - mean) / scale
    if vectors is not None:
        x = torch.cat([x, vectors], dim=1)
    scores = pack(lists, links, x @ w + b)
    return decode(data, lists, scores)


def decode(data, lists, scores):
    direct = [
        options[i] for options, i in zip(lists, scores.argmax(1).tolist(), strict=True)
    ]
    swaps = [
        p if NONE in (p, q) else q for p, q in zip(vote(data), direct, strict=True)
    ]
    return {"Свободный": direct, "Только замены": swaps}
