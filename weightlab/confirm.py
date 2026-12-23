"""Confirm a predeclared router edit on a disjoint item split."""

import argparse
import random
from collections import Counter
from math import comb
from pathlib import Path

ELEMENTS = [
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
    "Rf",
    "Db",
    "Sg",
    "Bh",
    "Hs",
    "Mt",
    "Ds",
    "Rg",
    "Cn",
    "Nh",
    "Fl",
    "Mc",
    "Lv",
    "Ts",
    "Og",
]
DOMAINS = ("math", "logic", "code", "facts")
ITEMS_PER_DOMAIN = 128
DEV_PER_DOMAIN = 16
QUESTIONS_PER_DIRECTION = ITEMS_PER_DOMAIN // 2


def _fact_index(i):
    """Both question directions for an element refer to the same fact."""
    if i < QUESTIONS_PER_DIRECTION:
        return i
    return i + len(ELEMENTS) - ITEMS_PER_DOMAIN


def _separate_facts(dev, holdout):
    counts = Counter(map(_fact_index, dev + holdout))
    holdout_facts = set(map(_fact_index, holdout))
    for pos, i in enumerate(dev):
        if _fact_index(i) not in holdout_facts:
            continue
        for other, j in enumerate(holdout):
            if (i < QUESTIONS_PER_DIRECTION) != (j < QUESTIONS_PER_DIRECTION):
                continue
            if counts[_fact_index(j)] == 1:
                dev[pos], holdout[other] = j, i
                break
        else:
            raise ValueError("Cannot separate atomic facts at this split size")


def bank(
    *,
    development_per_domain=DEV_PER_DOMAIN,
    confirmation_per_domain=ITEMS_PER_DOMAIN - DEV_PER_DOMAIN,
):
    rng = random.Random(61703)
    splits = [[], []]
    for domain in DOMAINS:
        indices = list(range(ITEMS_PER_DOMAIN))
        rng.shuffle(indices)
        groups = indices[:DEV_PER_DOMAIN], indices[DEV_PER_DOMAIN:]
        if domain == "facts":
            _separate_facts(*groups)
        for split, group in enumerate(groups):
            keys = list(range(4)) * (len(group) // 4)
            rng.shuffle(keys)
            for i, key in zip(group, keys, strict=True):
                a, b, c = 12 + i, rng.randint(3, 12), rng.randint(2, 9)
                if domain == "math":
                    stem, y = [
                        (f"Compute {a} + {b} * {c}.", a + b * c),
                        (f"A {a} by {b} rectangle has what perimeter?", 2 * (a + b)),
                        (f"What is {a} times {b} minus {c}?", a * b - c),
                        (f"Divide ({a * b + c} minus {c}) by {b}.", a),
                    ][i % 4]
                elif domain == "code":
                    stem, y = [
                        (f"Python: {a} // {b} + {c} equals?", a // b + c),
                        (
                            f"Python: len(range({c}, {a}, {b})) equals?",
                            len(range(c, a, b)),
                        ),
                        (f"Python: {a} % {b} + {c} equals?", a % b + c),
                        (f"Python: sum([{a}, {b}, {c}][1:]) equals?", b + c),
                    ][i % 4]
                elif domain == "logic":
                    stem = f"In a queue of {a}, Pia is number {b} from the front. What number from the back?"
                    y = a - b + 1
                    if i % 2:
                        stem = f"There are {a} runners. Sam is {b} places behind the runner in position {c}. What is Sam’s position?"
                        if a < b + c:
                            stem = stem.replace(f"{a} runners", f"{a + 150} runners")
                        y = b + c
                else:
                    n = _fact_index(i) + 1
                    if i < QUESTIONS_PER_DIRECTION:
                        stem = f"Which element symbol has atomic number {n}?"
                        y = ELEMENTS[n - 1]
                    else:
                        stem = f"What is the atomic number of {ELEMENTS[n - 1]}?"
                        y = n
                pool = (
                    [v for v in ELEMENTS if v != y]
                    if isinstance(y, str)
                    else [
                        v
                        for v in range(max(0, y - 10), y + 11)
                        if v != y and (domain != "facts" or 1 <= v <= len(ELEMENTS))
                    ]
                )
                choices = rng.sample(pool, 3)
                choices.insert(key, y)
                splits[split].append(
                    {"domain": domain, "stem": stem, "options": choices, "key": key}
                )
    for items in splits:
        rng.shuffle(items)
    for split, count in enumerate((development_per_domain, confirmation_per_domain)):
        if (
            type(count) is not int
            or count < 4
            or count % 4
            or count > len(splits[split]) // len(DOMAINS)
        ):
            raise ValueError("Invalid balanced subset size")
        seen = Counter()
        subset = []
        for row in splits[split]:
            key = row["domain"], row["key"]
            if seen[key] < count // 4:
                subset.append(row)
                seen[key] += 1
        splits[split] = subset
    return splits


def rotate(r):
    return {
        **r,
        "options": r["options"][1:] + r["options"][:1],
        "key": (r["key"] - 1) % 4,
    }


def paired(a, b, keys):
    wins = losses = changes = 0
    for x, y, k in zip(a, b, keys, strict=True):
        wins += x != k and y == k
        losses += x == k and y != k
        changes += x != y
    n = wins + losses
    return {
        "repairs": wins,
        "losses": losses,
        "changes": changes,
        "p": min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n),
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
        raise ValueError("Use a fresh output outside the model")
    from .adapters import evaluate_study

    evaluate_study(args.root, args.output, "confirm", **settings)


if __name__ == "__main__":
    main()
