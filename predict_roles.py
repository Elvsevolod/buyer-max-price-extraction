"""Generate a separate Services-only alternative from a validated baseline on CPU."""

import argparse
from pathlib import Path

import torch

from predict import load_xlm, predict_pair
from src.data import read, save, validate
from src.neural import Reader


def load_roles(folder):
    xlm = load_xlm(folder, roles=True)
    span = Reader.load(folder / "span", "span")
    if span.role is None:
        raise ValueError("Missing RuBERT role vector")
    return xlm, span


def replace_services(rows, baseline, prices):
    ids = [r["chat_id"] for r in rows if r["vertical"] == "Services"]
    changes = dict(zip(ids, prices, strict=True))
    return [changes.get(r["chat_id"], baseline[r["chat_id"]]) for r in rows]


def generate(source, control, output, models):
    if output.resolve() in (control.resolve(), source.resolve()):
        raise ValueError("Output must be separate from both inputs")
    rows = read(source)
    baseline = validate(rows, control)
    group = [r for r in rows if r["vertical"] == "Services"]
    prices = predict_pair(group, *models)
    save(rows, replace_services(rows, baseline, prices), output)
    final = validate(rows, output)
    changed = {key for key in baseline if baseline[key] != final[key]}
    if not changed.issubset({r["chat_id"] for r in group}):
        raise ValueError("Unexpected change outside Services")
    print(
        f"{len(rows)} rows, {len(group)} Services, {len(changed)} changed, {len(rows) - len(group)} other rows unchanged"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path("answer.csv"))
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Use the matched full-fit control without role vectors.",
    )
    args = parser.parse_args()
    torch.set_num_threads(5)
    if args.plain:
        folder = Path("dist/plain_weights")
        models = (load_xlm(folder), Reader.load(folder / "span", "span"))
        output = Path("dist/answer_services_plain.csv")
    else:
        models = load_roles(Path("dist/role_weights"))
        output = Path("dist/answer_services_roles.csv")
    generate(args.input, args.baseline, args.output or output, models)
