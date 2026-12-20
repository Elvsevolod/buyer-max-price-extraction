"""Alternative price boundaries for Services, anchored in real buyer mentions."""

import re
from collections import defaultdict

from src.data import NONE
from src.prices import extended
from src.services_rank import vote

# Extra words are restricted to scale and currency. No new digits or ranges.
PREFIX = re.compile(r"(?:тысяч[аиу]?|тыс\.?|миллион(?:а|ов)?|млн\.?)\s+", re.IGNORECASE)
SUFFIX = re.compile(
    r"\s*(?:(?:тыс\.?|тысяч[аиу]?|тыщ|[ткk]|т\.\s*р\.?|млн\.?|миллион(?:а|ов)?)\s*)?"
    r"(?:₽|р\.?|руб\.?|рубл(?:ь|я|ей))?",
    re.IGNORECASE,
)


def alternatives(row, x, s):
    """Only align substrings with identical digit sequences at the same offsets."""
    by_digits = defaultdict(list)
    for p in s:
        digits = re.sub(r"\D", "", p)
        if digits and p == p.strip():
            by_digits[digits].append(p)
    found = {}
    for hit in extended(row):
        anchor = hit.text
        if anchor not in x:
            continue
        msg = row["messages"][hit.message]["text"]
        for q in by_digits[re.sub(r"\D", "", anchor)]:
            if q in x:
                continue
            if q.startswith(anchor) and msg.startswith(q, hit.start):
                tail = q[len(anchor) :]
                valid = SUFFIX.fullmatch(tail) or (
                    tail == "." and re.search(r"(?:руб|тыс|р)$", anchor, re.IGNORECASE)
                )
            elif q.endswith(anchor) and msg[: hit.end].endswith(q):
                valid = PREFIX.fullmatch(q[: -len(anchor)])
            elif anchor.startswith(q):
                valid = SUFFIX.fullmatch(anchor[len(q) :]) or (
                    anchor == q + "." and re.search(r"(?:руб|тыс|р)$", q, re.IGNORECASE)
                )
            else:
                continue
            if valid:
                found[q] = max(found.get(q, float("-inf")), x[anchor])
    return found


def expand(data):
    return [(r, {**x, **alternatives(r, x, s)}, s) for r, x, s in data]


def edges_only(data):
    """Keep the original anchor and let the span reader choose its boundaries."""
    out = []
    for (r, x, s), p in zip(data, vote(data), strict=True):
        if p == NONE:
            out.append(p)
            continue
        choices = [p, *alternatives(r, {p: x[p]}, s)]
        out.append(max(choices, key=s.get))
    return out


def prefix_only(data):
    """Post-hoc check: never trim a currency or change a written suffix."""
    out = []
    for (r, x, s), p in zip(data, vote(data), strict=True):
        if not re.fullmatch(r"\d+(?:[.,]\d+)?", p):
            out.append(p)
            continue
        choices = [q for q in alternatives(r, {p: x[p]}, s) if q.endswith(p)]
        out.append(max([p, *choices], key=s.get))
    return out
