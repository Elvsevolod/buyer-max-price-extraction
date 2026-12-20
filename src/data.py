"""CSV contracts and exact-match scoring shared by notebooks and prediction."""

import csv
import json
from pathlib import Path

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["messages"] = json.loads(row.pop("payload"))
        if row["vertical"] not in VERTICALS or not all(
            isinstance(m["text"], str) and type(m["side"]) is bool
            for m in row["messages"]
        ):
            raise ValueError(f"Invalid record {row['chat_id']}")
    return rows


def save(rows, prices, path):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        for row, price in zip(rows, prices, strict=True):
            writer.writerow([row["chat_id"], price])
    validate(rows, path)


def validate(rows, path):
    expected = {r["chat_id"]: r for r in rows}
    answers = {}
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, strict=True)
        if next(reader, None) != ["chat_id", "target_price"]:
            raise ValueError("Invalid header")
        for key, price in reader:
            if key not in expected or key in answers or not price.strip():
                raise ValueError(f"Invalid row {key}")
            if price != NONE and not any(
                not m["side"] and price in m["text"] for m in expected[key]["messages"]
            ):
                raise ValueError(f"Not a buyer span: {key}")
            answers[key] = price
    if len(answers) != len(rows) or expected.keys() != answers.keys():
        raise ValueError("Mismatched ids")
    return answers


def score(rows, prices, verbose=False):
    totals = {v: [0, 0, 0] for v in VERTICALS}
    for r, p in zip(rows, prices, strict=True):
        t = r["target"]
        counts = totals[r["vertical"]]
        counts[0] += p != NONE
        counts[1] += t != NONE
        counts[2] += p == t != NONE
    result = {}
    for v, (p, t, c) in totals.items():
        result[v] = 2 * c / (p + t) if p + t else 0
        if verbose:
            print(
                f"{v:10} P={p:4} T={t:4} C={c:4}  precision={c / max(1, p):.3f} recall={c / max(1, t):.3f} F1={result[v]:.4f}"
            )
    result["macro"] = sum(result.values()) / 4
    return result


def split(root=Path("Данные_для_кандидатов")):
    from collections import defaultdict

    from sklearn.model_selection import train_test_split

    root = Path(root)
    train, val = [read(root / f"{name}.csv") for name in ("train", "val")]

    def key(r):
        return tuple((m["side"], m["text"]) for m in r["messages"])

    blocked = set(map(key, val))
    groups = defaultdict(list)
    for r in train:
        if key(r) not in blocked:
            groups[key(r)].append(r)
    clean = [
        g[0]
        for g in groups.values()
        if len({(r["vertical"], r["target"]) for r in g}) == 1
    ]
    assert len({r["chat_id"] for r in clean}) == len(clean)
    assert not {r["chat_id"] for r in clean}.intersection(r["chat_id"] for r in val)
    strata = [r["vertical"] + str(r["target"] != NONE) for r in clean]
    return train_test_split(clean, test_size=0.15, random_state=42, stratify=strata)
