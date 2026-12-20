"""One score per buyer mention, or independent start/end scores for extraction."""

import json
import math
import re
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from src.data import NONE
from src.prices import extended, spans


def tokenize_dialogue(row, tokenizer, mode):
    # Keep offsets in the original dialogue, including speaker boundaries.
    text = row["vertical"] + " "
    regions = []
    markers = {}
    if mode == "marked":
        by_start = {(s.message, s.start): s for s in extended(row)}
    for i, msg in enumerate(row["messages"]):
        text += "Продавец: " if msg["side"] else "Покупатель: "
        if mode == "marked":
            begin = len(text)
            cursor = 0
            for (j, a), s in by_start.items():
                if j == i:
                    text += msg["text"][cursor:a] + " "
                    markers[len(text) + len(tokenizer.mask_token)] = s.text
                    text += tokenizer.mask_token + " " + s.text + " "
                    cursor = s.end
            text += msg["text"][cursor:] + "\n"
            regions.append((begin, len(text) - 1, msg["side"]))
            continue
        regions.append((len(text), len(text) + len(msg["text"]), msg["side"]))
        text += msg["text"] + "\n"
    tokens = tokenizer(
        text, return_offsets_mapping=True, add_special_tokens=False, verbose=False
    )
    return tokens, text, regions, markers


def centered_start(position, size, width):
    return max(0, min(position - width // 2, size - width))


def encode(row, tokenizer, mode, limit=192, *, scoring=False):
    centered = mode == "centered" and row["vertical"] == "Services"
    if mode == "centered":
        mode = "marked"
    tokens, text, regions, markers = tokenize_dialogue(row, tokenizer, mode)
    offsets = tokens["offset_mapping"]
    starts = {a: i for i, (a, b) in enumerate(offsets)}
    ends = {b: i for i, (a, b) in enumerate(offsets)}
    gold = row.get("target", NONE)
    boundaries = []
    if mode == "marked":
        # XLM-R includes preceding whitespace in the mask token's start offset.
        boundaries = [(ends[b], ends[b], s) for b, s in markers.items() if b in ends]
    elif mode == "rank":
        for s in spans(row):
            a = regions[s.message][0]
            l, r = starts.get(a + s.start), ends.get(a + s.end)
            if l is not None and r is not None:
                boundaries.append((l, r, s.text))
    elif gold != NONE:
        for a, b, side in regions:
            if side:
                continue
            for m in re.finditer(r"(?<!\d)" + re.escape(gold) + r"(?!\d)", text[a:b]):
                l, r = starts.get(a + m.start()), ends.get(a + m.end())
                if l is not None and r is not None:
                    boundaries.append((l, r, gold))
    width = limit - 2
    if centered:
        # Several markers can share the same window at a dialogue boundary.
        positions = sorted(
            {centered_start(l, len(offsets), width) for l, _, _ in boundaries}
        )
    else:
        positions = range(0, len(offsets), width // 2)
    for start in positions:
        stop = min(start + width, len(offsets))
        local = [
            (l - start + 1, r - start + 1, s)
            for l, r, s in boundaries
            if start <= l <= r < stop
            # Train on every visible gold marker, but score each occurrence once.
            and (
                not centered
                or not scoring
                or centered_start(l, len(offsets), width) == start
            )
        ]
        if mode != "span" and not local:
            continue
        ids = (
            [tokenizer.cls_token_id]
            + tokens["input_ids"][start:stop]
            + [tokenizer.sep_token_id]
        )
        yield ids, local, offsets[start:stop], regions, text
        if stop == len(offsets):
            break


def role_signs(window, length):
    """Use original message regions, even if the window starts mid-message."""
    _, _, offsets, regions, _ = window
    signs = [0] * length
    i = 0
    for j, (start, end) in enumerate(offsets, 1):
        while i < len(regions) and regions[i][1] <= start:
            i += 1
        if i < len(regions):
            left, right, seller = regions[i]
            # XLM-R can include the preceding space in a mask token.
            if start < end and left < end <= right:
                signs[j] = -1 if seller else 1
    return signs


class Reader(nn.Module):
    def __init__(self, path, mode, *, roles=False):
        super().__init__()
        self.mode = mode
        # MPS cannot apply attention dropout in the fused XLM-R kernel.
        config = json.loads((Path(path) / "config.json").read_text())
        options = (
            {"attn_implementation": "eager"}
            if config["model_type"] == "xlm-roberta"
            else {}
        )
        self.encoder = AutoModel.from_pretrained(
            path, add_pooling_layer=False, local_files_only=True, **options
        )
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.head = nn.Linear(self.encoder.config.hidden_size, 2)
        self.dropout = nn.Dropout(0.1)
        self.role = (
            nn.Parameter(torch.zeros(self.encoder.config.hidden_size))
            if roles
            else None
        )

    def save(self, path):
        path = Path(path)
        self.encoder.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        if self.role is not None:
            torch.save(self.role.detach().cpu(), path / "role.pt")
        torch.save(self.head.state_dict(), path / "head.pt")

    @classmethod
    def load(cls, path, mode):
        role_path = Path(path) / "role.pt"
        model = cls(path, mode, roles=role_path.exists())
        if model.role is not None:
            with torch.no_grad():
                model.role.copy_(
                    torch.load(role_path, map_location="cpu", weights_only=True)
                )
        model.head.load_state_dict(
            torch.load(Path(path) / "head.pt", map_location="cpu", weights_only=True)
        )
        return model.eval()

    def forward(self, batch, device):
        length = 24 * math.ceil(max(len(x[0]) for x in batch) / 24)
        ids = [
            x[0] + [self.tokenizer.pad_token_id] * (length - len(x[0])) for x in batch
        ]
        ids = torch.tensor(ids, device=device)
        mask = ids.ne(self.tokenizer.pad_token_id)
        if self.role is None:
            h = self.encoder(ids, attention_mask=mask).last_hidden_state
        else:
            signs = torch.tensor(
                [role_signs(w, length) for w in batch],
                device=device,
                dtype=self.role.dtype,
            )
            words = self.encoder.get_input_embeddings()(ids)
            h = self.encoder(
                inputs_embeds=words + signs[:, :, None] * self.role, attention_mask=mask
            ).last_hidden_state
        return self.head(self.dropout(h)).masked_fill(~mask[:, :, None], -1e4)

    @torch.no_grad()
    def predict(self, rows, batch_size=32, *, limit=192):
        self.eval()
        result = [{} for r in rows]
        examples = [
            (i, w)
            for i, r in enumerate(rows)
            for w in encode(
                {**r, "target": NONE}, self.tokenizer, self.mode, limit, scoring=True
            )
        ]
        examples.sort(key=lambda pair: len(pair[1][0]))
        for k in range(0, len(examples), batch_size):
            group = examples[k : k + batch_size]
            z = (
                self([w for i, w in group], next(self.parameters()).device)
                .cpu()
                .numpy()
            )
            for (i, (ids, choices, offsets, regions, text)), logits in zip(group, z):
                if self.mode == "span":
                    choices = []
                    left, right = logits[1 : len(ids) - 1].T
                    for a in left.argsort()[-6:]:
                        for b in right.argsort()[-6:]:
                            if a <= b < a + 14:
                                lo, hi = offsets[a][0], offsets[b][1]
                                if any(
                                    not side and l <= lo < hi <= r
                                    for l, r, side in regions
                                ):
                                    choices.append((a + 1, b + 1, text[lo:hi]))
                for l, r, s in choices:
                    diff = float(logits[l, 0] + logits[r, 1] - logits[0].sum())
                    result[i][s] = max(diff, result[i].get(s, -math.inf))
        return result
