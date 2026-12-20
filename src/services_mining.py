"""Select difficult Services windows using inner out-of-fold predictions."""

from src.data import NONE
from src.services_rank import vote

VARIANTS = ("positive", "hard", "both")


def hard_negatives(inner):
    return {
        r["chat_id"]: p
        for (r, _, _), p in zip(inner, vote(inner), strict=True)
        if r["vertical"] == "Services" and r["target"] == NONE and p != NONE
    }


def boosted(row, choices, variant, hard):
    if row["vertical"] != "Services":
        return False
    if row["target"] != NONE:
        text = row["target"] if variant in ("positive", "both") else None
    else:
        text = hard.get(row["chat_id"]) if variant in ("hard", "both") else None
    return text is not None and any(s == text for _, _, s in choices)
