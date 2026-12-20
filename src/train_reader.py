"""Fine-tune a reader. Choose epochs using only the internal stop set."""

import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from src.data import NONE, score
from src.ensemble import select as choose
from src.neural import Reader, encode
from src.services_mining import boosted


def fit_reader(
    rows,
    path,
    mode,
    dest,
    epochs=4,
    batch_size=32,
    seed=42,
    freeze_layers=0,
    services_weight=1,
    variant=None,
    hard=None,
    limit=192,
    roles=False,
    full_fit=False,
):
    from transformers import get_linear_schedule_with_warmup

    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(6)
    if full_fit:
        train, stop = rows, None
    else:
        train, stop = train_test_split(
            rows,
            test_size=0.1,
            random_state=42,
            stratify=[r["vertical"] + str(r["target"] != NONE) for r in rows],
        )
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = Reader(path, mode, roles=roles).to(device)
    if freeze_layers:
        model.encoder.embeddings.requires_grad_(False)
        for layer in model.encoder.encoder.layer[:freeze_layers]:
            layer.requires_grad_(False)
    examples = []
    skipped = 0
    for row in train:
        windows = list(encode(row, model.tokenizer, mode, limit))
        positive = row["target"] != NONE
        if positive and not any(
            s == row["target"] for w in windows for l, r, s in w[1]
        ):
            skipped += 1
            continue
        for w in windows:
            labels = [(l, r) for l, r, s in w[1] if s == row["target"]]
            weight = services_weight if row["vertical"] == "Services" else 1
            if variant:
                weight = 2 if boosted(row, w[1], variant, hard) else 1
            examples.append((w, labels or [(0, 0)], weight))
    print(
        mode, device, "windows", len(examples), "missed positives", skipped, flush=True
    )
    if variant:
        print("boosted windows", sum(w == 2 for _, _, w in examples), flush=True)
    head_params = list(model.head.parameters())
    if model.role is not None:
        head_params.append(model.role)
    opt = torch.optim.AdamW(
        [
            {
                "params": model.encoder.parameters(),
                "lr": 6e-5 if batch_size == 32 else 2e-5,
            },
            {"params": head_params, "lr": 5e-4},
        ]
    )
    steps = (len(examples) + batch_size - 1) // batch_size
    schedule = get_linear_schedule_with_warmup(opt, steps // 3, epochs * steps)
    best = -1
    for ep in range(epochs):
        start = time.monotonic()
        random.shuffle(examples)
        examples.sort(key=lambda pair: len(pair[0][0]) // 24)
        batches = [
            examples[i : i + batch_size] for i in range(0, len(examples), batch_size)
        ]
        random.shuffle(batches)
        model.train()
        for batch in batches:
            opt.zero_grad()
            logits = model([w for w, _, _ in batch], device)
            labels = np.zeros(tuple(logits.shape), dtype=np.float32)
            for i, (_, pairs, _) in enumerate(batch):
                for a, b in pairs:
                    labels[i, a, 0] = labels[i, b, 1] = 1 / len(pairs)
            losses = -(logits.log_softmax(1) * torch.from_numpy(labels).to(device)).sum(
                1
            )
            if services_weight != 1 or variant:
                weights = np.asarray([w for _, _, w in batch], dtype=np.float32)
                # Same multiplier for start and end. Keep mean batch weight at 1.
                losses = losses * torch.from_numpy(
                    weights[:, None] / weights.mean()
                ).to(device)
            loss = losses.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
        if stop is None:
            print(
                "epoch", ep + 1, "seconds", round(time.monotonic() - start), flush=True
            )
            if ep + 1 == epochs:
                model.save(dest)
            continue
        outputs = model.predict(stop, batch_size, limit=limit)
        metric, threshold = max(
            (score(stop, [choose(d, t) for d in outputs])["macro"], t)
            for t in range(-5, 7)
        )
        print(
            "epoch",
            ep + 1,
            "internal F1",
            round(metric, 4),
            "threshold",
            threshold,
            "seconds",
            round(time.monotonic() - start),
            flush=True,
        )
        if metric > best:
            model.save(dest)
            Path(dest, "threshold.txt").write_text(str(threshold))
            best = metric
