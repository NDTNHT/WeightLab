"""Offline decoder reliability study."""

import argparse
import random
from pathlib import Path

import numpy as np

from .confirm import paired
from .swift_settings import Study

PER_FAMILY = Study().reliability_per_family
FAMILIES = 6
N = FAMILIES * PER_FAMILY
DEV_SIZE = 2 * PER_FAMILY
TEMPS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
THRESHOLD = 0.70
SKIPS = Study().bypass_layers


def items(per_family=PER_FAMILY):
    if (
        type(per_family) is not int
        or not 4 <= per_family <= PER_FAMILY
        or per_family % 4
    ):
        raise ValueError("Invalid reliability family size")
    rng = random.Random(71037)
    rows = []
    for family in range(FAMILIES):
        keys = list(range(4)) * (per_family // 4)
        rng.shuffle(keys)
        for i, k in enumerate(keys):
            a = 11 + i
            b = rng.randint(2, 8)
            letters = "".join(rng.sample("0123456789", 6))
            stem, y = [
                (f"What is the units digit of {a} plus {b}?", (a + b) % 10),
                (f"Which digit plus {a} gives {a + b}?", b),
                (f"What is the remainder when {a} is divided by {b}?", a % b),
                (
                    f"What is the third digit from the left in {letters}?",
                    int(letters[2]),
                ),
                (f"A box contains {a} marbles. Remove {a - b}. How many remain?", b),
                (f"In Python, what is len(range({a}, {a + b}))?", b),
            ][family]
            opts = rng.sample([n for n in range(10) if n != y], 3)
            opts.insert(k, y)
            rows.append({"family": family, "stem": stem, "options": opts, "key": k})
    if len({r["stem"] for r in rows}) != FAMILIES * per_family:
        raise ValueError("Duplicate stem")
    return rows


def prompt(row, rotation=0, mode="normal", *, options=None):
    if mode not in ("normal", "lines", "no_cue", "direct") or rotation not in range(4):
        raise ValueError("Invalid condition")
    fmt = options or Study()
    options = row["options"][rotation:] + row["options"][:rotation]
    sep = "\n" if mode == "lines" else " "
    text = sep.join(f"{k}. {v}" for k, v in zip("ABCD", options, strict=True))
    suffix = (
        "Reply with one digit only."
        if mode == "direct"
        else text + "\nAnswer with just the letter."
    )
    return fmt.wrap(row["stem"] + "\n" + suffix, cue=mode != "no_cue")


def probabilities(logits, temp=1.0):
    a = np.asarray(logits, dtype=float)
    if (
        a.ndim != 2
        or not len(a)
        or a.shape[1] != 4
        or not np.isfinite(a).all()
        or not np.isfinite(temp)
        or temp <= 0
    ):
        raise ValueError("Invalid A-D scores")
    p = np.exp((a - a.max(1, keepdims=True)) / temp)
    return p / p.sum(1, keepdims=True)


def metrics(p, k):
    p = np.asarray(p, dtype=float)
    k = np.asarray(k)
    if (
        p.shape != (len(k), 4)
        or not len(k)
        or k.ndim != 1
        or k.dtype.kind not in "iu"
        or (k < 0).any()
        or (k > 3).any()
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1)
    ):
        raise ValueError("Invalid probabilities or keys")
    pred = p.argmax(1)
    confidence = p.max(1)
    hits = pred == k
    groups = np.minimum((confidence * 5).astype(int), 4)
    ece = sum(
        abs(float((confidence - hits)[groups == i].sum())) for i in range(5)
    ) / len(k)
    return {
        "correct": int(hits.sum()),
        "confidence": float(confidence.mean()),
        "ece5": ece,
        "brier": float(((p - np.eye(4)[k]) ** 2).sum(1).mean()),
        "nll": float(-np.log(p[np.arange(len(k)), k].clip(1e-300)).mean()),
    }


def rotations(values):
    if len(values) != 4:
        raise ValueError("Four orders required")
    aligned = np.stack(
        [np.roll(probabilities(v), i, axis=1) for i, v in enumerate(values)]
    )
    return aligned.mean(0), aligned.argmax(2)


def summarize(data):
    rows = data["items"]
    per_family = data.get("per_family", PER_FAMILY)
    if (
        type(per_family) is not int
        or not 4 <= per_family <= PER_FAMILY
        or per_family % 4
    ):
        raise ValueError("Invalid family size")
    n = per_family * FAMILIES
    dev_size = 2 * per_family
    k = np.array([r["key"] for r in rows])
    gold = [str(r["options"][r["key"]]) for r in rows]
    test = slice(dev_size, None)
    dev = slice(dev_size)
    raw = data["scores"]
    probs = {name: probabilities(v) for name, v in raw.items()}
    base = probs["order0"]
    if (
        len(rows) != n
        or any(len(v) != n for v in probs.values())
        or len(data["direct"]) != n
    ):
        raise ValueError("Unexpected sample count")
    best = min(
        TEMPS,
        key=lambda t: metrics(probabilities(raw["order0"][:dev_size], t), k[dev])[
            "nll"
        ],
    )
    probs["calibrated"] = probabilities(raw["order0"], best)
    probs["pooled"], semantic = rotations([raw[f"order{i}"] for i in range(4)])
    trigger = base.max(1) < THRESHOLD
    probs["conditional"] = np.where(trigger[:, None], probs["global"], base)
    ref = base[test].argmax(1).tolist()
    results = {}
    for name, p in probs.items():
        if name.startswith("order") and name != "order0":
            p = np.roll(p, int(name[-1]), axis=1)
        results[name] = {
            **metrics(p[test], k[test]),
            **paired(ref, p[test].argmax(1).tolist(), k[test].tolist()),
        }
    direct = [v.strip() for v in data["direct"][test]]
    layers = []
    for i, values in enumerate(data["lens"]):
        pred = probabilities(values)[test].argmax(1)
        hit = pred == k[test]
        layers.append(
            {
                "block": i,
                "correct": int(hit.sum()),
                "lost_by_final": int((hit & (np.array(ref) != k[test])).sum()),
            }
        )
    return {
        "dev": dev_size,
        "holdout": n - dev_size,
        "temperature": best,
        "conditional_n": int(trigger[test].sum()),
        "consistent": int((semantic[:, test] == semantic[0, test]).all(0).sum()),
        "always_correct": int((semantic[:, test] == k[test]).all(0).sum()),
        "letter_counts": np.bincount(
            np.concatenate([probs[f"order{i}"][test].argmax(1) for i in range(4)]),
            minlength=4,
        ).tolist(),
        "direct_digit": sum(v in list("0123456789") for v in direct),
        "direct_correct": sum(v == y for v, y in zip(direct, gold[test], strict=True)),
        "conditions": results,
        "lens": layers,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    from .swift_settings import study_arguments

    args, settings = study_arguments(parser)
    if args.output.exists() or args.output.resolve().is_relative_to(
        args.root.resolve()
    ):
        raise ValueError("Choose a new directory outside the model")
    from .adapters import evaluate_study

    evaluate_study(args.root, args.output, "reliability", **settings)


if __name__ == "__main__":
    main()
