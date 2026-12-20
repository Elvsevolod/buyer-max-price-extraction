"""Nested cross-fitting for Services. Only train.csv supplies examples."""

import json
from pathlib import Path

from sklearn.model_selection import StratifiedKFold

from src.data import NONE, split
from src.services_mining import VARIANTS, hard_negatives

ROOT = Path(".local/services_cv")
FOLDS = (0, 1, 2)


def partitions():
    fit, _ = split()
    services = [r for r in fit if r["vertical"] == "Services"]
    other = [r for r in fit if r["vertical"] != "Services"]
    cv = StratifiedKFold(3, shuffle=True, random_state=42)
    groups = [
        [services[i] for i in idx]
        for _, idx in cv.split(services, [r["target"] != NONE for r in services])
    ]
    assert len({r["chat_id"] for g in groups for r in g}) == len(services)
    return other, groups


def runs():
    for k in FOLDS:
        yield (k,)
        yield tuple(i for i in FOLDS if i != k)


def folder(train):
    return ROOT / ("fit_" + "".join(map(str, train)))


def marked_name(xlm_weight, variant):
    if variant is None:
        return "marked" if xlm_weight == 1 else f"marked_w{xlm_weight}"
    if variant not in VARIANTS or xlm_weight != 1:
        raise ValueError("Choose one weighting scheme")
    return "marked_" + variant


def mine(train, groups):
    a, b = train
    inner = predictions((a,), b, groups) + predictions((b,), a, groups)
    return hard_negatives(inner)


def train_pair(
    train,
    other,
    groups,
    *,
    xlm_weight=1,
    variant=None,
    limit=192,
    inference_only=False,
    centered=False,
    roles=False,
    seed=42,
):
    from contextlib import nullcontext
    from tempfile import TemporaryDirectory

    import torch

    from src.neural import Reader
    from src.train_reader import fit_reader

    rows = other + [r for i in train for r in groups[i]]
    held = [r for i in FOLDS if i not in train for r in groups[i]]
    assert not {r["chat_id"] for r in rows}.intersection(r["chat_id"] for r in held)
    hard = mine(train, groups) if variant in ("hard", "both") else {}
    assert hard.keys() <= {r["chat_id"] for r in rows if r["target"] == NONE}
    base = folder(train)
    base.mkdir(exist_ok=True, parents=True)
    for mode, path, epochs, batch, frozen in [
        ("marked", "xlm", 2, 16, 8),
        ("span", "rubert", 4, 32, 0),
    ]:
        if (xlm_weight != 1 or variant or centered) and mode == "span":
            continue
        name = marked_name(xlm_weight, variant) if mode == "marked" else mode
        if roles:
            name += "_roles"
        if seed != 42:
            name += f"_seed{seed}"
        dest = base / name
        if centered:
            mode = "centered"
            name += "_center_eval" if inference_only else "_center"
        if limit != 192:
            name += f"_eval{limit}" if inference_only else f"_ctx{limit}"
        output = base / (name + ".json")
        if output.exists():
            print("cached", output)
            continue
        print("fit", train, name, len(rows), "held", len(held), flush=True)
        temporary = roles or seed != 42
        with TemporaryDirectory(dir=base) if temporary else nullcontext() as tmpdir:
            if not inference_only:
                dest = Path(tmpdir) if temporary else base / name
                fit_reader(
                    rows,
                    ".local/" + path,
                    mode,
                    dest,
                    epochs=epochs,
                    batch_size=batch,
                    freeze_layers=frozen,
                    services_weight=xlm_weight,
                    variant=variant,
                    hard=hard,
                    limit=limit,
                    roles=roles,
                    seed=seed,
                )
            reader = Reader.load(dest, mode)
            if roles:
                assert reader.role is not None and reader.role.norm().item() > 0
                print("role norm", reader.role.norm().item(), flush=True)
        # Match the precision of the published checkpoints.
        for key, p in reader.named_parameters():
            if mode == "span" or key.startswith(
                ("head.", *(f"encoder.encoder.layer.{i}." for i in range(8, 12)))
            ):
                with torch.no_grad():
                    p.copy_(p.half().float())
        scores = reader.predict(held, batch, limit=limit)
        del reader
        tmp = output.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({r["chat_id"]: d for r, d in zip(held, scores, strict=True)})
        )
        tmp.replace(output)


def predictions(
    train, k, groups, *, xlm_weight=1, variant=None, suffix="", xlm_suffix=""
):
    assert k not in train
    xs, ss = [
        json.loads((folder(train) / (mode + suffix + ".json")).read_text())
        for mode in (marked_name(xlm_weight, variant) + xlm_suffix, "span")
    ]
    expected = {r["chat_id"] for i in FOLDS if i not in train for r in groups[i]}
    assert xs.keys() == ss.keys() == expected
    return [(r, xs[r["chat_id"]], ss[r["chat_id"]]) for r in groups[k]]


def outer(k, groups):
    a, b = [i for i in FOLDS if i != k]
    meta = predictions((a,), b, groups) + predictions((b,), a, groups)
    test = predictions((a, b), k, groups)
    return meta, test


if __name__ == "__main__":
    other, groups = partitions()
    for train in runs():
        train_pair(train, other, groups)
