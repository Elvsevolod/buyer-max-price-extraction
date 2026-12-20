"""Download pinned public checkpoints for experiments 41–45 only."""

import argparse
import hashlib
from pathlib import Path

from fetch_models import fetch

MODELS = {
    "small": (
        "MTSAIR/RuModernBertSmallTripleMerge",
        "05301da6cd818189deb19ca528a509e1f759c1dc",
        "8f4808fea7b0d22ede424c1d23774c8b1e96d48749e329b9d4c1c105d735929c",
    ),
    "base": (
        "MTSAIR/RuModernBertBaseTripleMerge",
        "b34670b0e4d3db74bbb2e4f7607238b05669821e",
        "f1206d53c5e23f69870f0983b149da387fdcb6f0a54dbfc95cc49fe8cf3956fd",
    ),
    "vk": (
        "deepvk/RuModernBERT-base",
        "797f7ff2a4c6e873525e7c3f0a2afb5746bd226f",
        "3d219e3777862dbe138159400dc2088428fc8bd2171bbbc3d0b533f729c639ad",
    ),
    "gliner": (
        "fastino/gliner2.5-multi-v1",
        "7b005274e82da37dcf1f5fd9d6a2ef413c6a004c",
        "c1ff4ec0bc00031c15530b8f3c33d3677f27949e6a0cb52e1247a6224b6c5395",
    ),
}


def verify(name):
    root = Path(".local/encoders") / name
    with (root / "model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != MODELS[name][2]:
            raise ValueError(f"Check weights in {root}")
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=MODELS)
    for key in parser.parse_args().models:
        repo, revision, digest = MODELS[key]
        files = [
            "config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "model.safetensors",
        ]
        if key == "vk":
            files.append("special_tokens_map.json")
        if key == "gliner":
            files.append("encoder_config/config.json")
        for file in files:
            fetch(
                f"encoders/{key}/{file}",
                f"{repo}/resolve/{revision}/{file}",
                digest if file.endswith("safetensors") else None,
            )
        print(key, "OK")
