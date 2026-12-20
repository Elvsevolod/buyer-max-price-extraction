"""Fold-local controls for notebooks 39 and 40. No test data."""

from src.data import NONE
from src.services_selective import best_threshold, fit_filtered, rank


def inner_cutoff(k, groups):
    """Rebuild the notebook 38 B threshold without using the held-out fold k."""
    from sklearn.model_selection import StratifiedKFold

    from src.services_cv import FOLDS, predictions

    x, y = [i for i in FOLDS if i != k]
    data, scores = [], []
    for source, dest in ((x, y), (y, x)):
        part = predictions((source,), dest, groups)
        labels = [r["target"] != NONE for r, _, _ in part]
        cv = StratifiedKFold(2, shuffle=True, random_state=42)
        for train_i, valid_i in cv.split(part, labels):
            train = [part[i] for i in train_i]
            valid = [part[i] for i in valid_i]
            data.extend(valid)
            scores.extend(rank(valid, fit_filtered(train)))
    ids = {r["chat_id"] for r, _, _ in data}
    assert len(ids) == len(data) == len(groups[x]) + len(groups[y])
    assert ids.isdisjoint(r["chat_id"] for r in groups[k])
    return best_threshold(data, scores, "share")


def swap_only(base, proposed):
    """Keep the original decision to answer, including when a reranker abstains."""
    return [
        old if NONE in (old, new) else new
        for old, new in zip(base, proposed, strict=True)
    ]
