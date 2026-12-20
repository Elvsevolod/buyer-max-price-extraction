"""Combine aligned Services predictions from independent training runs."""

from collections import Counter

from src.data import NONE
from src.ensemble import combine
from src.services_rank import vote


def aligned(runs):
    for group in zip(*runs, strict=True):
        if len({r["chat_id"] for r, x, s in group}) != 1:
            raise ValueError("Different dialogue order")
        yield group


def mean_votes(runs):
    predictions = []
    for group in aligned(runs):
        members = []
        for r, x, s in group:
            members.extend([("xlm", x, 0, 1), ("span", s, -1, 1)])
        predictions.append(combine(members))
    return predictions


def majority(runs):
    predictions = []
    for group in aligned(runs):
        best, count = Counter(vote(group)).most_common(1)[0]
        predictions.append(best if count > len(group) / 2 else NONE)
    return predictions
