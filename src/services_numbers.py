"""Numerical features for the frozen Services shortlist. Keep original strings."""

import re
from math import log1p

import numpy as np

from src.data import NONE
from src.ensemble import select
from src.services_rank import matrix, model, shortlist, vote

AMOUNT = re.compile(
    r"(?P<number>\d{1,3}(?:\s\d{3})+|\d+)"
    r"(?P<fraction>[.,]\d{1,2})?\s*"
    r"(?P<scale>к|k|тыс\.?|тысяч[аиу]?|т\.?|млн\.?|миллион(?:а|ов)?)?\s*"
    r"(?P<currency>₽|р\.?|руб\.?|рубл(?:ь|я|ей))?",
    re.IGNORECASE,
)


def amount(text):
    """Integer hundredths. Bare numbers can be compared only with other bare numbers."""
    match = AMOUNT.fullmatch(text)
    if not match:
        return None
    integer = "".join(match["number"].split())
    if len(integer) > 10 or (len(integer) > 1 and integer[0] == "0"):
        return None
    fraction = (match["fraction"] or "")[1:].ljust(2, "0")
    scale = (match["scale"] or "").lower()
    factor = 1_000_000 if scale.startswith("м") else 1000 if scale else 1
    return (int(integer) * 100 + int(fraction)) * factor, bool(
        scale or match["currency"]
    )


def number_features(row, prices):
    # Compare only numeric candidates occurring as standalone amounts.
    mentions = {}
    for p in prices:
        value = amount(p)
        if value is None:
            continue
        pat = re.compile(r"(?<!\d)" + re.escape(p) + r"(?!\d)")
        for i, m in enumerate(row["messages"]):
            if m["side"]:
                continue
            for hit in pat.finditer(m["text"]):
                left = m["text"][: hit.start()]
                upper = bool(re.search(r"\d\s*(?:[-–—]|до)\s*$", left, re.IGNORECASE))
                mentions[p] = (value, (i, hit.start()), upper)

    out = {p: [0] * 7 for p in prices}
    for p, ((v, unit), pos, upper) in mentions.items():
        others = [
            (w, j)
            for q, ((w, u), j, _) in mentions.items()
            if q != p and u == unit and j != pos
        ]
        earlier = [(j, w) for w, j in others if j < pos]
        previous = max(earlier)[1] if earlier else None
        out[p] = [
            1,
            unit,
            log1p(v / 100),
            upper,
            any(v < w for w, _ in others),
            bool(others) and all(v >= w for w, _ in others),
            0 if previous is None else int(v > previous) - int(v < previous),
        ]
    return out


def features(data, extra):
    links, x = matrix(data, True)
    if not links or extra is None:
        return links, x
    maps = [extra(r, shortlist(r, a, b)) for r, a, b in data]
    return links, np.column_stack((x, [maps[i][p] for i, p in links]))


def constrained(train, held, extra=None):
    """Repeat notebook 14, allowing only substitutions of one price for another."""
    links, x = features(train, extra)
    y = [int(train[i][0]["target"] == p) for i, p in links]
    lr = model("lr").fit(x, y)
    links, x = features(held, extra)
    base = vote(held)
    if not links:
        return base
    scores = [{} for _ in held]
    for (i, p), prob in zip(links, lr.predict_proba(x)[:, 1], strict=True):
        scores[i][p] = float(prob)
    proposed = [select(s, 0.4) for s in scores]
    return [b if NONE in (b, p) else p for b, p in zip(base, proposed, strict=True)]
