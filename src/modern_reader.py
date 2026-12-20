"""Experiments 41–44. Train one global ModernBERT block and a two-logit head."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizerFast

from fetch_readers import verify
from src.neural import Reader

EXPERIMENTS = {
    41: ("small", "span"),
    42: ("base", "span"),
    43: ("base", "marked"),
    44: ("vk", "marked"),
}
ROOT = Path(".local/readers")


def tokenizer(path):
    settings = json.loads((path / "tokenizer_config.json").read_text())
    if settings.get("tokenizer_class") != "TokenizersBackend":
        return AutoTokenizer.from_pretrained(path, local_files_only=True)
    # MTS exports the tokenizer with Transformers 5. Use its serialized BPE
    # and special-token names directly under the project's Transformers 4.
    return PreTrainedTokenizerFast(
        tokenizer_file=str(path / "tokenizer.json"),
        **{
            k: v
            for k, v in settings.items()
            if k.endswith("_token") and isinstance(v, str)
        },
    )


def backbone(path):
    config = json.loads((path / "config.json").read_text())
    options = {}
    if "rope_parameters" in config:
        rope = config["rope_parameters"]
        options["global_rope_theta"] = rope["full_attention"]["rope_theta"]
        options["local_rope_theta"] = rope["sliding_attention"]["rope_theta"]
    model, info = AutoModel.from_pretrained(
        path,
        local_files_only=True,
        attn_implementation="eager",
        reference_compile=False,
        output_loading_info=True,
        **options,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Incomplete ModernBERT encoder")
    return model.eval()


class ModernReader(Reader):
    """Reuse the original window decoder. Cache only frozen, unlabelled features."""

    def __init__(self, number, *, config_dir=None):
        nn.Module.__init__(self)
        name, self.mode = EXPERIMENTS[number]
        path = verify(name) if config_dir is None else config_dir
        self.tokenizer = tokenizer(path)
        if config_dir is None:
            self.encoder = backbone(path)
        else:
            # The full checkpoint supplies every tensor, including the embeddings.
            config = AutoConfig.from_pretrained(path, local_files_only=True)
            self.encoder = AutoModel.from_config(config, attn_implementation="eager")
        last = self.encoder.layers.pop(-1)
        assert last.attn.local_attention == (-1, -1)
        self.head = nn.ModuleDict(
            {
                "last": last,
                "norm": self.encoder.final_norm,
                "drop": nn.Dropout(0.1),
                "out": nn.Linear(self.encoder.config.hidden_size, 2),
            }
        )
        self.encoder.final_norm = nn.Identity()
        self.encoder.requires_grad_(False)
        self.cache = {}

    @classmethod
    def load_cpu(cls, number):
        model = cls(number)
        path = ROOT / str(number) / "head.pt"
        model.head.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)
        )
        return model.eval()

    @torch.no_grad()
    def features(self, windows, device):
        keys = [tuple(w[0]) for w in windows]
        missing = [key for key in keys if key not in self.cache]
        if missing:
            length = max(map(len, missing))
            pad = self.tokenizer.pad_token_id
            ids = torch.tensor(
                [list(k) + [pad] * (length - len(k)) for k in missing], device=device
            )
            self.encoder.eval()
            states = (
                self.encoder(ids, attention_mask=ids.ne(pad))
                .last_hidden_state.half()
                .cpu()
            )
            for key, h in zip(missing, states, strict=True):
                self.cache[key] = h[: len(key)].clone()
        x = pad_sequence([self.cache[k] for k in keys], batch_first=True)
        return x.to(device=device, dtype=torch.float32)

    def forward(self, batch, device):
        x = self.features(batch, device)
        positions = torch.arange(x.size(1), device=device).unsqueeze(0)
        valid = (
            positions < torch.tensor([len(w[0]) for w in batch], device=device)[:, None]
        )
        mask = (~valid[:, None, None, :]).float() * torch.finfo(x.dtype).min
        h = self.head["last"](x, attention_mask=mask, position_ids=positions)[0]
        logits = self.head["out"](self.head["drop"](self.head["norm"](h)))
        return logits.masked_fill(~valid[:, :, None], -1e4)
