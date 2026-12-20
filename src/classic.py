"""Two independent baselines for a buyer mention."""

import re

import numpy as np

from src.data import NONE, VERTICALS
from src.prices import context, extended

CUES = [
    r"забер|возьм|беру|купл|готов|могу|предлож|бюджет|максим|потолок|устро",
    r"отда|отдад|уступ|прода|продад|соглас|рассмотр|можно|можете|сдела",
    r"скид|скин|сброс|доплат|достав|торг|обмен|сдач|пересыл",
    r"тел|номер|час|врем|минут|адрес|год|метр|кил|штук|размер|км",
    r"дорог|много|нет|не |нужн|последн|миним|сколько",
    r"\?|если|сегодня|сразу|сейчас|налич|приед",
]


def features(row, s, position, count):
    before, after = context(row, s)
    num = re.sub(r"\D", "", s.text)
    messages = row["messages"]
    prev = messages[s.message - 1]["text"].lower() if s.message else ""
    x = [row["vertical"] == v for v in VERTICALS]
    x += [
        len(before),
        len(after),
        len(messages),
        s.message,
        position,
        count,
        count - position,
        len(s.text),
        len(num),
        int(num[:9] or 0),
        len(num) - len(num.rstrip("0")),
        bool(re.search(r"[.,]", s.text)),
        bool(re.search(r"[а-я₽]", s.text.lower())),
        bool(re.search(r"\s", s.text)),
        bool(re.search(r"\b(за|до|по|есть|в|на)\s*$", before)),
        bool(re.search(r"^\s*([%:/-]|шт|дн|лет|год|км|час|мин|м2|мм)", after)),
        before.count("\n"),
        after.count("\n"),
        s.text.lower() in prev,
    ]
    for part in (before[-35:], after[:35], prev[-60:]):
        x.extend(bool(re.search(pat, part)) for pat in CUES)
    return x


def dataset(rows, train):
    links, texts, numbers, labels = [], [], [], []
    for i, r in enumerate(rows):
        choices = extended(r)
        if (
            train
            and r["target"] != NONE
            and not any(s.text == r["target"] for s in choices)
        ):
            continue
        for j, s in enumerate(choices):
            left, right = context(r, s)
            texts.append(
                r["vertical"]
                + " "
                + left[-55:]
                + " <"
                + re.sub(r"\d", "0", s.text)
                + ">"
                + right[:55]
            )
            numbers.append(features(r, s, j, len(choices)))
            links.append((i, s.text))
            labels.append(s.text == r.get("target"))
    return links, texts, np.asarray(numbers, dtype=float), np.array(labels)


def fit(rows, kind):
    _, texts, x, y = dataset(rows, True)
    if kind == "cat":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            iterations=350,
            depth=6,
            learning_rate=0.09,
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
            thread_count=6,
        ).fit(x, y)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    return make_pipeline(
        TfidfVectorizer(
            analyzer="char", ngram_range=(2, 5), min_df=3, sublinear_tf=True
        ),
        LogisticRegression(C=8, solver="liblinear", max_iter=250),
    ).fit(texts, y)


def predict(model, rows, kind):
    links, texts, x, _ = dataset(rows, False)
    out = [{} for r in rows]
    if links:
        probs = model.predict_proba(x if kind == "cat" else texts)[:, 1]
        for (i, s), p in zip(links, probs):
            out[i][s] = max(float(p), out[i].get(s, 0.0))
    return out
