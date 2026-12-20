"""Joint answerability and listwise price extraction on frozen reader scores."""

import torch
from torch import nn
from torch.nn import functional as F

from src.data import NONE
from src.services_listwise import decode, design, targets


def batch(data, stats=None):
    lists, links, x = design(data)
    if stats is None:
        stats = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-6)
    mean, scale = stats
    # Slot 0 has a fixed score for NONE. Only real candidates enter the max pool.
    shape = (len(data), max(map(len, lists)))
    features = x.new_zeros((*shape, x.shape[1]))
    mask = torch.zeros(shape, dtype=torch.bool)
    if links:
        i, j = zip(*links)
        features[list(i), list(j)] = (x - mean) / scale
        mask[list(i), list(j)] = True
    return lists, features, mask, stats


class Joint(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(width, 24), nn.ReLU())
        self.price = nn.Linear(24, 1)
        self.present = nn.Linear(24, 1)

    def forward(self, features, mask):
        h = self.shared(features)
        scores = self.price(h).squeeze(-1).masked_fill(~mask, -1e4)
        scores[:, 0] = 0
        pooled = (h * mask.unsqueeze(-1)).amax(1)
        return scores, self.present(pooled).squeeze(-1)


def train_joint(data, weight, seed=42):
    lists, x, mask, stats = batch(data)
    y = targets(data, lists)
    available = torch.tensor(
        [r["target"] != NONE for r, _, _ in data], dtype=torch.float32
    )
    torch.manual_seed(seed)
    model = Joint(x.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)
    for _ in range(80):
        opt.zero_grad()
        scores, binary = model(x, mask)
        loss = F.cross_entropy(scores, y) + weight * F.binary_cross_entropy_with_logits(
            binary, available
        )
        loss.backward()
        opt.step()
    return model.eval(), stats


@torch.no_grad()
def predict_joint(data, trained):
    model, stats = trained
    lists, x, mask, _ = batch(data, stats)
    scores, binary = model(x, mask)
    return decode(data, lists, scores), (binary > 0).tolist()
