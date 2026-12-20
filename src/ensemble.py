"""Combine independent exact-text votes; the empty decision is explicit."""

from math import exp

from src.data import NONE


def select(scores, threshold):
    return (
        max(scores, key=scores.get)
        if scores and max(scores.values()) > threshold
        else NONE
    )


def combine(members, cut=0.5):
    """Center each reader on its internal threshold. A missing span gets no vote."""
    totals = {}
    weight = 0
    for name, scores, threshold, w in members:
        weight += w
        for price, value in scores.items():
            if name in ("cat", "lr"):
                # Calibrate the decision boundary without changing 0 and 1.
                p = (
                    value
                    * (1 - threshold)
                    / (value * (1 - threshold) + (1 - value) * threshold)
                )
            else:
                p = 1 / (1 + exp((threshold - value) / 2))
            totals[price] = totals.get(price, 0.0) + w * p
    return select(totals, cut * weight)
