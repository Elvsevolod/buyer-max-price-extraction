"""Small CPU classifiers for candidate correctness and dialogue answerability."""

import random

import torch

from src.data import NONE
from src.neural import Reader
from src.services_context import marked_context, options, swap, utterance


def encode_text(model, texts):
    tok = model.tokenizer
    sequences = tok(texts, add_special_tokens=False, verbose=False)["input_ids"]
    ids = []
    for tokens in sequences:
        if len(tokens) > 190:
            tokens = tokens[:95] + tokens[-95:]
        ids.append([tok.cls_token_id, *tokens, tok.sep_token_id])
    return ids


def logits(model, batch):
    pad = model.tokenizer.pad_token_id
    width = max(map(len, batch))
    ids = torch.tensor([seq + [pad] * (width - len(seq)) for seq in batch])
    states = model.encoder(ids, attention_mask=ids.ne(pad)).last_hidden_state
    return model.head(model.dropout(states[:, 0]))


def train_classifier(texts, labels, seed=42):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Reader(".local/rubert", "classification")
    model.encoder.embeddings.requires_grad_(False)
    encoded = encode_text(model, texts)
    assert len(encoded) == len(labels)
    opt = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 5e-5},
            {"params": model.head.parameters(), "lr": 5e-4},
        ]
    )
    model.train()
    losses = []
    order = list(range(len(encoded)))
    for _ in range(4):
        rng.shuffle(order)
        order.sort(key=lambda i: len(encoded[i]) // 24)
        batches = [order[j : j + 24] for j in range(0, len(order), 24)]
        rng.shuffle(batches)
        total = 0
        for idx in batches:
            opt.zero_grad()
            scores = logits(model, [encoded[i] for i in idx])
            gold = torch.tensor([labels[i] for i in idx], dtype=torch.long)
            loss = torch.nn.functional.cross_entropy(scores, gold)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        losses.append(round(total / len(order), 4))
    print(
        "Примеров",
        len(encoded),
        "положительных",
        sum(labels),
        "loss",
        losses,
        flush=True,
    )
    return model.eval()


@torch.no_grad()
def predict(model, texts):
    encoded = encode_text(model, texts)
    probs = []
    for start in range(0, len(encoded), 32):
        scores = logits(model, encoded[start : start + 32])
        probs.extend(scores.softmax(dim=-1)[:, 1].tolist())
    return probs


def rank_texts(data, links):
    return [
        f"Цена {price} | {marked_context(data[i][0], price)}" for i, price, _ in links
    ]


def train_ranker(data, seed=42):
    links = list(options(data))
    labels = [int(data[i][0]["target"] == price) for i, price, _ in links]
    return train_classifier(rank_texts(data, links), labels, seed)


def rank(model, data):
    links = list(options(data))
    neural = predict(model, rank_texts(data, links))
    # Features 2 and 7 are the two centered reader votes.
    mixed = [
        (prob + (values[2] + values[7]) / 2) / 2
        for (_, _, values), prob in zip(links, neural, strict=True)
    ]
    return {"RuBERT": swap(data, links, neural), "Смешанный": swap(data, links, mixed)}


def dialogues(data):
    return [" | ".join(utterance(m) for m in r["messages"]) for r, _, _ in data]


def train_verifier(data, seed=42):
    labels = [int(r["target"] != NONE) for r, _, _ in data]
    return train_classifier(dialogues(data), labels, seed)


def verify(data, probs):
    from src.services_rank import vote

    base = vote(data)
    relaxed = vote(data, (0, -1, 0.5, 0.4))
    reject = []
    restore = []
    both = []
    for (r, _, _), p, q, prob in zip(data, base, relaxed, probs, strict=True):
        drop = prob < 0.25 and p != NONE
        add = (
            prob > 0.75
            and p == NONE
            and q != NONE
            and q.strip() == q
            and q
            and any(not m["side"] and q in m["text"] for m in r["messages"])
        )
        reject.append(NONE if drop else p)
        restore.append(q if add else p)
        both.append(NONE if drop else restore[-1])
    return {"Отказы": reject, "Возвраты": restore, "Оба": both}
