"""Small fold-local masked language adaptation. No messages are written to disk."""

import random

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, BertForMaskedLM

from src.services_context import marked_context, utterance
from src.services_listwise import design, fit_linear, predict_linear


def masked_examples(data, tok, seed):
    rng = random.Random(seed)
    texts = [" | ".join(utterance(m) for m in r["messages"]) for r, _, _ in data]
    samples = []
    for seq in tok(texts, add_special_tokens=False, verbose=False)["input_ids"]:
        start = rng.randint(0, max(0, len(seq) - 94))
        tokens = seq[start : start + 94]
        if not tokens:
            continue
        indices = rng.sample(
            range(len(tokens)), min(6, max(1, round(0.15 * len(tokens))))
        )
        labels = [-100] * len(tokens)
        for i in indices:
            labels[i] = tokens[i]
            tokens[i] = tok.mask_token_id
        samples.append(
            ([tok.cls_token_id, *tokens, tok.sep_token_id], [-100, *labels, -100])
        )
    return samples


def language_loss(net, samples, pad, optimizer=None):
    net.train(optimizer is not None)
    total = count = 0
    for start in range(0, len(samples), 16):
        batch = samples[start : start + 16]
        width = max(len(x) for x, _ in batch)
        ids = torch.tensor([x + [pad] * (width - len(x)) for x, y in batch])
        y = torch.tensor([y + [-100] * (width - len(y)) for x, y in batch])
        valid = y != -100
        with torch.set_grad_enabled(optimizer is not None):
            states = net.bert(ids, attention_mask=ids.ne(pad)).last_hidden_state
            # The output vocabulary is large. Project masked positions only.
            loss = F.cross_entropy(net.cls(states[valid]), y[valid])
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.bert.parameters(), 1.0)
                optimizer.step()
        n = int(valid.sum())
        total += loss.item() * n
        count += n
    return round(total / count, 4)


@torch.no_grad()
def vectors(data, net, tok):
    lists, links, _ = design(data)
    texts = [
        lists[i][j] + " | " + marked_context(data[i][0], lists[i][j], False)
        for i, j in links
    ]
    seq = tok(texts, add_special_tokens=False, verbose=False)["input_ids"]
    out = torch.empty((len(seq), net.config.hidden_size))
    order = sorted(range(len(seq)), key=lambda i: len(seq[i]))
    net.eval()
    for start in range(0, len(order), 48):
        ix = order[start : start + 48]
        batch = [[tok.cls_token_id, *seq[i][:62], tok.sep_token_id] for i in ix]
        width = max(map(len, batch))
        ids = torch.tensor([x + [tok.pad_token_id] * (width - len(x)) for x in batch])
        mask = ids.ne(tok.pad_token_id)
        h = net.bert(ids, attention_mask=mask).last_hidden_state
        out[ix] = (h * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
    return out


def evaluate_encoder(train, sets, net, tok):
    x = vectors(train, net, tok)
    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(1e-6)

    # Match the order of magnitude of the 21 tabular features.
    def transform(v):
        return 0.25 * (v - mean) / scale

    params = fit_linear(train, vectors=transform(x))
    return {
        name: predict_linear(data, params, vectors=transform(vectors(data, net, tok)))
        for name, data in sets.items()
    }


def domain_run(train, sets):
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(".local/rubert", local_files_only=True)
    net = BertForMaskedLM.from_pretrained(".local/rubert", local_files_only=True)
    net.bert.embeddings.requires_grad_(False)
    net.cls.requires_grad_(False)
    probe = masked_examples(next(iter(sets.values()))[:128], tok, 99)
    samples = masked_examples(train, tok, 42)
    before = language_loss(net, probe, tok.pad_token_id)
    plain = evaluate_encoder(train, sets, net, tok)
    optimizer = torch.optim.AdamW(net.bert.encoder.parameters(), lr=2e-5)
    random.Random(42).shuffle(samples)
    loss = language_loss(net, samples, tok.pad_token_id, optimizer)
    after = language_loss(net, probe, tok.pad_token_id)
    print(
        "Текстов",
        len(samples),
        "ошибка обучения",
        loss,
        "контроль масок до / после",
        before,
        after,
    )
    adapted = evaluate_encoder(train, sets, net, tok)
    return plain, adapted
