"""Small experiments on frozen reader outputs for Services only."""

import re
from math import exp

import numpy as np

from src.data import NONE, score
from src.ensemble import combine, select

DEFAULT = (0, -1, 0.5, 0.5)


def vote(data, params=DEFAULT):
    tx, ts, w, cut = params
    return [
        combine([("xlm", x, tx, w), ("span", s, ts, 1 - w)], cut) for r, x, s in data
    ]


def f1(data, guesses):
    return score([r for r, x, s in data], guesses)["Services"]


def calibrate(data, grid):
    return max(grid, key=lambda params: f1(data, vote(data, params)))


def compare(data, base, guess):
    truth = [r["target"] for r, x, s in data]
    fixed = sum(b != t == p for b, t, p in zip(base, truth, guess, strict=True))
    broken = sum(b == t != p for b, t, p in zip(base, truth, guess, strict=True))
    print(
        f"F1 {f1(data, guess):.4f}  Δ {f1(data, guess) - f1(data, base):+.4f}  исправлено {fixed:3}  испорчено {broken:3}"
    )


def interval(data, base, guess):
    """Paired bootstrap on dialogues. Resample counts of identical outcomes."""
    from collections import Counter

    counts = Counter(
        (
            int(r["target"] != NONE),
            int(b != NONE),
            int(b == r["target"] != NONE),
            int(p != NONE),
            int(p == r["target"] != NONE),
        )
        for (r, _, _), b, p in zip(data, base, guess, strict=True)
    )
    n = len(data)
    weights = np.random.default_rng(42).multinomial(
        n, np.array(list(counts.values())) / n, size=5000
    )
    t, b, cb, p, cp = (weights @ np.array(list(counts))).T
    return np.quantile(2 * cp / (p + t) - 2 * cb / (b + t), [0.025, 0.975]).round(4)


def shortlist(row, x, s):
    options = dict.fromkeys(
        sorted(x, key=x.get, reverse=True)[:3] + sorted(s, key=s.get, reverse=True)[:3]
    )
    return [
        a
        for a in options
        if a.strip() == a
        and a
        and a != NONE
        and any(not m["side"] and a in m["text"] for m in row["messages"])
    ]


def evidence(scores, a, threshold):
    # Missing and low-confidence candidates have different flags.
    if a not in scores:
        return [0, 0, 0, 0, 0]
    value = scores[a] - threshold
    rank = sum(v > scores[a] for v in scores.values())
    margin = scores[a] - max([threshold] + [v for k, v in scores.items() if k != a])
    return [1, value, 1 / (1 + exp(-value / 2)), 1 / (rank + 1), margin]


def context(row, a):
    msgs = row["messages"]
    i = max(i for i, m in enumerate(msgs) if not m["side"] and a in m["text"])
    left, _, right = msgs[i]["text"].rpartition(a)
    around = (left[-45:] + " " + right[:45]).lower()
    return [
        i / max(1, len(msgs) - 1),
        len(a),
        bool(re.search(r"[а-я₽]", a.lower())),
        bool(re.search(r"бюджет|готов|потолок|максим|улож|рассчитыв", around)),
        bool(re.search(r"прода|отда|выкуп|скуп", around)),
        bool(re.search(r"предложили|наш[её]л|нашла|делали|обошл", around)),
        bool(re.search(r"за час|в час|за метр|за штуку|за день|в сутки", around)),
        "?" in around,
    ]


def matrix(data, with_context):
    links, features = [], []
    for i, (r, x, s) in enumerate(data):
        options = shortlist(r, x, s)
        for a in options:
            left = evidence(x, a, 0)
            right = evidence(s, a, -1)
            values = (
                left
                + right
                + [len(options), left[2] + right[2], left[3] == right[3] == 1]
            )
            if with_context:
                values += context(r, a)
            links.append((i, a))
            features.append(values)
    return links, np.asarray(features, dtype=float)


def model(kind):
    if kind == "lr":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500))
    if kind == "cat":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            depth=4,
            iterations=120,
            learning_rate=0.06,
            random_seed=42,
            thread_count=4,
            verbose=False,
            allow_writing_files=False,
        )
    raise ValueError(kind)


def rerank(train, test, kind, with_context, cut=0.4):
    links, X = matrix(train, with_context)
    y = [int(train[i][0]["target"] == a) for i, a in links]
    clf = model(kind).fit(X, y)
    links, X = matrix(test, with_context)
    scores = [{} for _ in test]
    if links:
        for (i, a), p in zip(links, clf.predict_proba(X)[:, 1], strict=True):
            scores[i][a] = float(p)
    return [select(d, cut) for d in scores]
