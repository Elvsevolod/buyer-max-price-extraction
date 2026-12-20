"""Cross-fit replacements of one or both readers on fixed Services partitions."""

import json
from functools import lru_cache
from pathlib import Path

import torch

from src.data import NONE
from src.ensemble import select
from src.services_listwise import fit_linear
from src.services_rank import evidence, f1, shortlist
from src.services_selective import (
    Ranking,
    best_threshold,
    conflict,
    decide,
    rank,
)

ROOT = Path(".local/readers")
SPANS = (41, 42, 45)
MARKED = (43, 44)
SEEDS = (42, 17, 73)


@lru_cache(maxsize=32)
def load_scores(number, train, seed):
    folder = ROOT / str(number)
    key = "".join(map(str, train))
    return json.loads((folder / f"fit_{key}_{seed}.json").read_text())


@lru_cache(maxsize=1)
def zero_shot():
    return json.loads((ROOT / "45/scores.json").read_text())


def scores(number, train, seed):
    return zero_shot() if number == 45 else load_scores(number, train, seed)


def replace(data, number, train, seed):
    """Align the replacement by chat ID, never by file ordering."""
    new = scores(number, train, seed)
    if number in SPANS:
        return [(r, x, new[r["chat_id"]]) for r, x, _ in data]
    if number in MARKED or number == 47:
        return [(r, new[r["chat_id"]], s) for r, _, s in data]
    raise ValueError(number)


def read_fold(train, held, groups, seed=42, number=None):
    from src.services_cv import FOLDS, predictions

    assert held not in train
    suffix = "" if seed == 42 else f"_seed{seed}"
    data = predictions(train, held, groups, suffix=suffix)
    if number is None:
        return data
    if number != 45:
        expected = {r["chat_id"] for i in FOLDS if i not in train for r in groups[i]}
        assert scores(number, train, seed).keys() == expected
    return replace(data, number, train, seed)


def inner(k, groups, number=None):
    from src.services_cv import FOLDS

    a, b = [i for i in FOLDS if i != k]
    parts = [read_fold((i,), j, groups, number=number) for i, j in ((a, b), (b, a))]
    ids = {r["chat_id"] for part in parts for r, _, _ in part}
    assert ids.isdisjoint(r["chat_id"] for r in groups[k])
    assert len(ids) == sum(map(len, parts))
    return parts


def held(k, groups, seed, number=None):
    from src.services_cv import FOLDS

    return read_fold(tuple(i for i in FOLDS if i != k), k, groups, seed, number)


def standalone(data, number):
    idx = 2 if number in SPANS else 1
    return [case[idx] for case in data]


def single_cutoff(data, values):
    ranked = [
        Ranking(
            tuple(d),
            select(d, -float("inf")),
            max(d.values(), default=-float("inf")),
            0.0,
        )
        for d in values
    ]
    return best_threshold(data, ranked, "margin")


def coverage(data):
    """Positive examples where the true answer reaches the shortlist."""
    return sum(
        r["target"] != NONE and r["target"] in shortlist(r, x, s) for r, x, s in data
    )


def fit(data, extra=None):
    clean = [case for case in data if not conflict(case)]
    return fit_linear(clean, vectors=features(clean, extra))


def evaluate(data, model, extra=None):
    return rank(data, model, vectors=features(data, extra))


def calibrate(parts, extra=None):
    """Repeat the two inner subdivisions of notebook 38, one direction at a time."""
    from sklearn.model_selection import StratifiedKFold

    valid, ranked = [], []
    for part in parts:
        labels = [r["target"] != NONE for r, _, _ in part]
        cv = StratifiedKFold(2, shuffle=True, random_state=42)
        for train_i, valid_i in cv.split(part, labels):
            train = [part[i] for i in train_i]
            test = [part[i] for i in valid_i]
            valid.extend(test)
            ranked.extend(evaluate(test, fit(train, extra), extra))
    return best_threshold(valid, ranked, "share")


def control():
    params = json.loads(Path("listwise_filtered.json").read_text())
    return tuple(
        torch.tensor(params[k], dtype=torch.float32)
        for k in ("mean", "scale", "weight", "bias")
    )


def pick(data, candidates):
    """Select a reader by its single-model F1 on training-side predictions."""
    quality = {}
    for number, mapping in candidates.items():
        values = [mapping[r["chat_id"]] for r, _, _ in data]
        cut = single_cutoff(data, values)
        quality[number] = f1(data, [select(d, cut) for d in values])
    return tuple(max(pool, key=quality.get) for pool in (MARKED, SPANS)), quality


def features(data, extra):
    """Notebook 46 keeps the shortlist and adds bounded, per-string evidence."""
    if extra is None:
        return None
    values = []
    for row, x, s in data:
        for price in shortlist(row, x, s):
            vector = []
            for mapping in extra:
                score = mapping[row["chat_id"]]
                present, _, strength, inverse_rank, _ = evidence(score, price, 0)
                vector.extend([present, strength, inverse_rank])
            values.append(vector)
    return torch.tensor(values, dtype=torch.float32).reshape(-1, 6)


def paired(data, extra):
    """Alternative 46: replace both readers using the same two chosen models."""
    marked, span = extra
    return [(r, marked[r["chat_id"]], span[r["chat_id"]]) for r, _, _ in data]


def pool(data, train_groups, seed=42):
    """Merge predictions only for each block's assigned rows (key for inner folds)."""
    result = {}
    for number in MARKED + SPANS:
        by_id = {}
        for rows, train in zip(data, train_groups, strict=True):
            mapping = scores(number, train, seed)
            for r, _, _ in rows:
                key = r["chat_id"]
                assert key not in by_id
                by_id[key] = mapping[key]
        result[number] = by_id
    return result


def compare_fold(k, groups, number):
    from src.services_cv import FOLDS

    ref = inner(k, groups)
    ref_model = fit(ref[0] + ref[1])
    ref_cut = calibrate(ref)
    ab = tuple(i for i in FOLDS if i != k)
    chosen = ()
    pair_calibration = None
    extra = None
    if number == 46:
        parts = ref
        candidates = pool(parts, [(i,) for i in ab])
        chosen, _ = pick(parts[0] + parts[1], candidates)
        extra = [candidates[i] for i in chosen]
        pair_parts = [paired(block, extra) for block in parts]
        pair_model = fit(pair_parts[0] + pair_parts[1])
        pair_cut = calibrate(pair_parts)
    else:
        parts = inner(k, groups, number)
    train = parts[0] + parts[1]
    model = fit(train, extra)
    cut = calibrate(parts, extra)
    if not chosen:
        single = single_cutoff(train, standalone(train, number))
    result = {}
    for seed in SEEDS:
        base = held(k, groups, seed)
        ref_scores = evaluate(base, ref_model)
        if chosen:
            data = base
            added = [scores(i, ab, seed) for i in chosen]
        else:
            data = replace(base, number, ab, seed)
            added = None
        pred = evaluate(data, model, added)
        out = {
            36: decide(ref_scores),
            38: decide(ref_scores, "share", ref_cut),
            number: decide(pred, "share", cut),
        }
        if chosen:
            pair_scores = evaluate(paired(base, added), pair_model)
            out["pair"] = decide(pair_scores, "share", pair_cut)
            # Keep raw held-out scores for the final fit-only cutoff.
            if seed == 42:
                pair_calibration = pair_scores
        else:
            out["solo"] = [select(d, single) for d in standalone(data, number)]
        result[seed] = data, out, pred
    return result, cut, chosen, pair_calibration
