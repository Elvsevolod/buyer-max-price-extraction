"""Fetch the pinned CPU base. Pass --experiments for notebook-only models."""

import argparse
import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen

ENCODERS = {
    "rubert": (
        "cointegrated/rubert-tiny2",
        "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae",
        "26ebb6db2a68593c54c74902d7a74f332da66297693f965cc9f1b0af4abf3894",
    ),
    "xlm": (
        "FacebookAI/xlm-roberta-base",
        "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
        "6fd4797bc397c3b8b55d6bb5740366b57e6a3ce91c04c77f22aafc0c128e6feb",
    ),
}


def fetch(target, source, digest=None):
    target = Path(".local") / target
    target.parent.mkdir(exist_ok=True, parents=True)
    file = target if target.exists() else target.with_suffix(".partial")
    if file != target:
        print("Downloading", target)
        with (
            urlopen("https://huggingface.co/" + source, timeout=120) as stream,
            file.open("wb") as out,
        ):
            shutil.copyfileobj(stream, out)
    if digest:
        with file.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum failed: {file}")
    if file != target:
        file.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", action="store_true")
    args = parser.parse_args()
    for name, (repo, revision, digest) in ENCODERS.items():
        if not args.experiments and name != "xlm":
            continue
        files = [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors",
        ]
        if name == "rubert":
            files += ["special_tokens_map.json", "vocab.txt"]
        for filename in files:
            fetch(
                f"{name}/{filename}",
                f"{repo}/resolve/{revision}/{filename}",
                digest if filename.endswith("safetensors") else None,
            )
    if not args.experiments:
        print("XLM-R ready")
        raise SystemExit(0)
    fetch(
        "small.gguf",
        "Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
    )
    fetch(
        "big.gguf",
        "unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
    )
    for filename in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "merges.txt",
        "vocab.json",
        "model.safetensors.index.json",
        "model.safetensors",
    ]:
        fetch(
            f"qlora/{filename}",
            "mlx-community/Qwen2.5-1.5B-Instruct-4bit/resolve/8b403126fc14f14cfc99bb4cfa72ecbc129ea677/"
            + filename,
            "0979f33d1bc58afcf696d13f57977644e7b11a6f0eec3e631d8e9463d18c0717"
            if filename == "model.safetensors"
            else None,
        )
