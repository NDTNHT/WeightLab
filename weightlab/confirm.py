"""Confirm a predeclared router edit on a disjoint item split."""

import argparse
import random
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


def bank():
    rng = random.Random(61703)
    splits = [[], []]
    for domain in DOMAINS:
        indices = list(range(128))
        rng.shuffle(indices)
        for split, group in enumerate((indices[:16], indices[16:])):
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
                    n = i % 64 + 1
                    if i < 64:
                        stem = f"Which element symbol has atomic number {n}?"
                        y = ELEMENTS[n - 1]
                    else:
                        stem = f"What is the atomic number of {ELEMENTS[n - 1 + 54]}?"
                        y = n + 54
                pool = (
                    [v for v in ELEMENTS if v != y]
                    if isinstance(y, str)
                    else [
                        v
                        for v in range(max(0, y - 10), y + 11)
                        if v != y and (domain != "facts" or v <= 118)
                    ]
                )
                choices = rng.sample(pool, 3)
                choices.insert(key, y)
                splits[split].append(
                    {"domain": domain, "stem": stem, "options": choices, "key": key}
                )
    for items in splits:
        rng.shuffle(items)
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
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(
        args.root.resolve()
    ):
        raise ValueError("Use a fresh output outside the model")
    from .confirm_gpu import evaluate

    evaluate(args.root, args.output)


if __name__ == "__main__":
    main()
