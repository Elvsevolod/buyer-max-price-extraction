"""Experiments on frozen Services predictions. No access to test labels."""

import json
import re
from pathlib import Path

from src.data import NONE, read, split
from src.services_rank import evidence, shortlist, vote


def diagnostics():
    """Use the CPU predictions saved by notebook 11, aligned by chat ID."""
    saved = json.loads(Path(".local/services_audit.json").read_text())
    for name, data in [
        ("dev", split()[1]),
        ("val", read("Данные_для_кандидатов/val.csv")),
    ]:
        by_id = {r["chat_id"]: r for r in data if r["vertical"] == "Services"}
        assert set(by_id) == {key for key, _, _, _ in saved[name]}
        cases = [(by_id[key], x, s) for key, x, s, _ in saved[name]]
        assert vote(cases) == [p for _, _, _, p in saved[name]]
        yield name, cases


def candidates(row, x, s, original):
    def two(values):
        return dict(sorted(values.items(), key=lambda item: -item[1])[:2])

    return (
        list(dict.fromkeys([original] + shortlist(row, two(x), two(s))))
        if original != NONE
        else []
    )


def utterance(m):
    return ("Продавец " if m["side"] else "Покупатель ") + m["text"]


def marked_context(row, price, neighbors=True):
    """Mark whole numeric mentions first. Keep at most the first and last context."""
    messages = row["messages"]
    pattern = re.compile(r"(?<!\d)" + re.escape(price) + r"(?!\d)")
    hits = []
    partial = []
    for i, m in enumerate(messages):
        if m["side"] or price not in m["text"]:
            continue
        matches = list(pattern.finditer(m["text"]))
        if matches:
            hits.extend((i, a.start()) for a in matches)
        else:
            partial.append((i, m["text"].index(price)))
    loc = hits or partial
    contexts = []
    for i, pos in loc if len(loc) <= 2 else [loc[0], loc[-1]]:
        text = messages[i]["text"]
        before = text[max(0, pos - 75) : pos]
        end = pos + len(price)
        middle = f"Покупатель {before} [ {price} ] {text[end : end + 75]}"
        parts = [middle]
        if neighbors and i:
            prev = messages[i - 1]
            parts.insert(0, utterance({**prev, "text": prev["text"][-80:]}))
        if neighbors and i + 1 < len(messages):
            nxt = messages[i + 1]
            parts.append(utterance({**nxt, "text": nxt["text"][:80]}))
        contexts.append(" | ".join(parts))
    return " / ".join(contexts)


def options(data):
    for i, ((r, x, s), p) in enumerate(zip(data, vote(data), strict=True)):
        prices = candidates(r, x, s, p)
        if len(prices) < 2:
            continue
        for price in prices:
            a, b = evidence(x, price, 0), evidence(s, price, -1)
            numeric = a + b + [a[2] + b[2], len(prices), int(price == p)]
            yield i, price, numeric


def swap(data, links, probabilities, cut=0.4):
    result = vote(data)
    best = {}
    for (i, price, _), prob in zip(links, probabilities, strict=True):
        if prob > best.get(i, cut):
            result[i] = price
            best[i] = prob
    return result


def linear_scores(train, test, mode):
    import numpy as np
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def matrix(data, links):
        rows = []
        for i, price, nums in links:
            text = (
                marked_context(data[i][0], price, mode == "neighbors")
                if mode != "numeric"
                else ""
            )
            rows.append(nums + [re.sub(r"\d", "0", text)])
        return np.asarray(rows, dtype=object)

    left, right = list(options(train)), list(options(test))
    descriptors = [("scores", StandardScaler(), slice(0, len(left[0][2])))]
    if mode != "numeric":
        descriptors.append(
            (
                "text",
                TfidfVectorizer(
                    analyzer="char", ngram_range=(2, 5), min_df=3, sublinear_tf=True
                ),
                len(left[0][2]),
            )
        )
    transform = ColumnTransformer(
        descriptors, transformer_weights={"text": 5} if mode != "numeric" else None
    )
    x = transform.fit_transform(matrix(train, left))
    y = [int(train[i][0]["target"] == price) for i, price, _ in left]
    lr = LogisticRegression(
        C=0.1, solver="liblinear", max_iter=500, random_state=42
    ).fit(x, y)
    return swap(
        test, right, lr.predict_proba(transform.transform(matrix(test, right)))[:, 1]
    )
