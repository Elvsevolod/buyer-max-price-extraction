"""One fixed zero-shot entity query, decoded locally inside buyer turns only."""

import json
import math
import os
from pathlib import Path

LABEL = "предложенная покупателем цена или бюджет"
ROOT = Path(".local/readers/45")


def dialogue(row):
    text = ""
    buyers = []
    for msg in row["messages"]:
        text += "Продавец: " if msg["side"] else "Покупатель: "
        if not msg["side"]:
            buyers.append((len(text), len(text) + len(msg["text"])))
        text += msg["text"] + "\n"
    return text, buyers


def decode(text, buyers, entities):
    result = {}
    for ent in entities:
        lo, hi = ent["start"], ent["end"]
        if not any(a <= lo < hi <= b for a, b in buyers):
            continue
        assert text[lo:hi] == ent["text"]
        price = text[lo:hi].strip()
        if not price:
            continue
        p = min(1 - 1e-6, max(1e-6, ent["confidence"]))
        value = math.log(p / (1 - p))
        result[price] = max(result.get(price, -math.inf), value)
    return result


def load():
    os.environ["HF_HUB_OFFLINE"] = "1"
    from gliner2 import AutoExtractor

    from fetch_readers import verify

    return AutoExtractor.from_pretrained(str(verify("gliner"))).cpu().eval()


def predict(model, rows):
    items = [dialogue(r) for r in rows]
    outputs = model.batch_extract_entities_long(
        [text for text, _ in items],
        [LABEL],
        batch_size=8,
        threshold=0.1,
        chunk_size=200,
        chunk_overlap=52,
        include_confidence=True,
        include_spans=True,
    )
    return [
        decode(text, buyers, out["entities"][LABEL])
        for (text, buyers), out in zip(items, outputs, strict=True)
    ]


def generate():
    import torch

    from src.data import read, split

    torch.set_num_threads(5)
    ROOT.mkdir(exist_ok=True, parents=True)
    file = ROOT / "scores.json"
    if file.exists():
        return
    fit, dev = split()
    val = read("Данные_для_кандидатов/val.csv")
    rows = [r for r in fit + dev + val if r["vertical"] == "Services"]
    model = load()
    scores = {}
    for i in range(0, len(rows), 256):
        block = rows[i : i + 256]
        cache = ROOT / f"part_{i}.json"
        if not cache.exists():
            results = predict(model, block)
            part = {r["chat_id"]: v for r, v in zip(block, results, strict=True)}
            cache.with_suffix(".tmp").write_text(json.dumps(part, allow_nan=False))
            cache.with_suffix(".tmp").replace(cache)
        chunk = json.loads(cache.read_text())
        assert chunk.keys() == {r["chat_id"] for r in block}
        scores.update(chunk)
        print(
            len(scores),
            "/",
            len(rows),
            "predicted",
            sum(map(bool, scores.values())),
            flush=True,
        )
    assert len(scores) == len(rows)
    file.with_suffix(".tmp").write_text(json.dumps(scores, allow_nan=False))
    file.with_suffix(".tmp").replace(file)


if __name__ == "__main__":
    generate()
