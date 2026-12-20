"""Public CPU assets for experiment 47. Never uploads data or requires a token."""

import hashlib
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from fetch_models import ENCODERS
from fetch_readers import MODELS

ROOT = Path(".local/deepvk-47-v1")
GITHUB = "https://github.com/Elvsevolod/buyer-max-price-extraction/releases/download/deepvk-47-v1"
CHECKPOINT = {
    "full.pt": "a2397b6012fd48619fb5c3a8f223a63dafc100cf6688cfc877984bbacd34a140",
    "ranker.json": "20b967b3cba07ae94210d0d09bb4c97aac3bb7b763978ab254630ba6d82b7432",
}
VK = {
    "config.json": "5f3f50b3550e02831039ea9a1cb14d8f379af387f128dad55fff019dfaff935e",
    "tokenizer_config.json": "1449e1cc853d257335e3715a6068a53c15f321bdfb0f0d0ae6bdbd7d6b41c148",
    "tokenizer.json": "c166ae391d765915521dce27bf940cc9c7bff5050260f652f9327a7df1b9cd56",
    "special_tokens_map.json": "2ea3c1eb27baf06d75115d453c067c1832d7101a97243b298a4af8d59c916d62",
}
XLM = {
    "config.json": "d66ed8cd4f2a93b358c245e50736fa389ed4f35c0bae7aad0b32abb20c62b579",
    "tokenizer_config.json": "994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce",
    "tokenizer.json": "a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c",
    "model.safetensors": ENCODERS["xlm"][2],
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, path, expected):
    if path.exists() and digest(path) == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        print("Downloading", path, flush=True)
        try:
            with TemporaryDirectory(dir=path.parent) as tmp:
                temp = Path(tmp) / path.name
                with (
                    requests.get(url, stream=True, timeout=(30, 120)) as response,
                    temp.open("wb") as out,
                ):
                    response.raise_for_status()
                    for block in response.iter_content(1024 * 1024):
                        out.write(block)
                if digest(temp) != expected:
                    raise ValueError(f"SHA-256 mismatch: {path}")
                temp.replace(path)
                return
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def prepare():
    repo, rev, _ = ENCODERS["xlm"]
    vk, vrev, _ = MODELS["vk"]
    for url, folder, files in [
        (f"https://huggingface.co/{repo}/resolve/{rev}", Path(".local/xlm"), XLM),
        (f"https://huggingface.co/{vk}/resolve/{vrev}", ROOT / "vk", VK),
        (GITHUB, ROOT, CHECKPOINT),
    ]:
        for name, expected in files.items():
            download(f"{url}/{name}", folder / name, expected)


if __name__ == "__main__":
    prepare()
