"""Offline decoder contextual study."""

import argparse
from pathlib import Path

import numpy as np

from .swift_settings import Study

DEFAULTS = Study()


def questions(count=DEFAULTS.pilot_count):
    rows = []
    for i in range(count):
        a, b, c = 13 + i, 3 + i % 7, 2 + i % 5
        text, answer = [
            (
                f"A shelf has {a} books. Add {b}, then remove {c}. How many remain?",
                a + b - c,
            ),
            (
                f"There are {b} bags of {c} apples and {a} loose apples. How many apples in total?",
                b * c + a,
            ),
            (
                f"What is the sum of the integers from {b} through {b + c}, inclusive?",
                sum(range(b, b + c + 1)),
            ),
            (
                f"A bus starts with {a} people. At each of {c} stops, {b} more board. Nobody leaves. How many are aboard?",
                a + b * c,
            ),
        ][i % 4]
        key = (i + i // 4) % 4
        opts = [answer - 2, answer + 1, answer + 3]
        opts.insert(key, answer)
        labels = " ".join(f"{ch}. {v}" for ch, v in zip("ABCD", opts, strict=True))
        rows.append(
            {
                "prompt": text + "\n" + labels + "\nAnswer with just the letter.",
                "options": opts,
                "key": key,
            }
        )
    return rows


def grade(logits, keys):
    x = np.asarray(logits, dtype=float)
    if (
        x.shape != (len(keys), 4)
        or not keys
        or not np.isfinite(x).all()
        or any(type(i) is not int or not 0 <= i < 4 for i in keys)
    ):
        raise ValueError("Invalid forced choices")
    at = np.arange(len(keys)), keys
    pred = x.argmax(1)
    other = x.copy()
    other[at] = -np.inf
    return {
        "logits": x.tolist(),
        "answers": pred.tolist(),
        "correct": int((pred == keys).sum()),
        "margins": (x[at] - other.max(1)).tolist(),
    }


def match(norms, hits, target, factor):
    size = abs(1 - factor) * norms[target]
    pool = [i for i, n in enumerate(norms) if i != target and n >= size and n > 0]
    if not size or len(pool) < 2:
        raise ValueError("Cannot match controls")
    pool.sort(
        key=lambda i: (
            abs(int(hits[i]) - int(hits[target])),
            abs(norms[i] - norms[target]),
            i,
        )
    )
    return [(i, float(1 - size / norms[i])) for i in pool[:2]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    from .swift_settings import study_arguments

    args, settings = study_arguments(parser)
    if args.output.exists() or args.output.resolve().is_relative_to(
        args.root.resolve()
    ):
        raise ValueError("Use a new output outside the checkpoint")
    from .adapters import evaluate_study

    evaluate_study(args.root, args.output, "contextual", **settings)


if __name__ == "__main__":
    main()
