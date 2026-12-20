"""Generate answer.csv using local checkpoints on CPU."""

import argparse
from pathlib import Path

import torch

from src.data import read, save
from src.ensemble import combine
from src.neural import Reader


def load_xlm(folder, *, roles=False):
    reader = Reader(Path(".local/xlm"), "marked", roles=roles)
    update = torch.load(folder / "xlm.pt", map_location="cpu", weights_only=True)
    expected = {
        k
        for k in reader.state_dict()
        if k.startswith(
            (
                "head.",
                "encoder.encoder.layer.8.",
                "encoder.encoder.layer.9.",
                "encoder.encoder.layer.10.",
                "encoder.encoder.layer.11.",
            )
        )
    }
    if roles:
        expected.add("role")
    if update.keys() != expected:
        raise ValueError("Incomplete XLM-R checkpoint")
    reader.load_state_dict(update, strict=False)
    return reader.eval()


def predict(rows, folder):
    return predict_pair(rows, load_xlm(folder), Reader.load(folder / "span", "span"))


def predict_pair(rows, marked_reader, span_reader):
    # Both encoders must support the same exact fragment to exceed 0.5.
    xlm = marked_reader.predict(rows, batch_size=16)
    span = span_reader.predict(rows)
    return [
        combine([("xlm", x, 0, 1), ("span", s, -1, 1)], cut=0.5)
        for x, s in zip(xlm, span, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("weights"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")
    torch.set_num_threads(5)
    rows = read(args.input)
    prices = predict(rows, args.model)
    save(rows, prices, args.output)
    print(f"{len(rows)} answers saved to {args.output}")


if __name__ == "__main__":
    main()
