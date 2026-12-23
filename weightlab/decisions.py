"""Semantic margins and matched permutations. Scores are in display order."""

from collections import Counter, defaultdict
from itertools import combinations
from typing import Annotated

import numpy as np
from pydantic import BaseModel, Field, validate_call

from .behavior import Name, Split, Trials, paired_evaluation

Score = Annotated[float, Field(strict=True, ge=-1e30, le=1e30)]
Threshold = Annotated[float, Field(strict=True, ge=0, le=1e30)]
Options = Annotated[list[Name], Field(min_length=2, max_length=32)]


def _distribution(values):
    if not len(values):
        return None
    keys = ("min", "p05", "median", "p95", "max")
    return {
        "mean": float(np.mean(values)),
        **dict(zip(keys, np.percentile(values, [0, 5, 50, 95, 100]).tolist())),
    }


class MarginPair(BaseModel, extra="forbid"):
    item: Name
    baseline: Score
    edited: Score


@validate_call
def decision_boundary_sensitivity(
    pairs: Annotated[list[MarginPair], Field(min_length=1, max_length=4096)],
    threshold: Threshold = 0.1,
    split: Split = "development",
    trials: Trials = 1,
) -> dict[str, object]:
    """Compare signed correct-minus-best-other margins on independent items. Zero is not a win. Threshold is in score units, not probability."""
    if len({p.item for p in pairs}) != len(pairs):
        raise ValueError("Expected one pair per distinct item")
    before = np.array([p.baseline for p in pairs])
    after = np.array([p.edited for p in pairs])
    delta = after - before

    def describe(mask):
        d = delta[mask]
        return {
            "n": len(d),
            "baseline": _distribution(before[mask]),
            "edited": _distribution(after[mask]),
            "change": _distribution(d),
            "improved": int((d > 0).sum()),
            "worsened": int((d < 0).sum()),
            "repaired": int((mask & (before <= 0) & (after > 0)).sum()),
            "regressed": int((mask & (before > 0) & (after <= 0)).sum()),
        }

    high = np.abs(before) > threshold
    correct = before > 0
    edited_high = np.abs(after) > threshold
    edited_correct = after > 0
    return {
        "threshold": threshold,
        "overall": describe(np.ones(len(pairs), dtype=bool)),
        "baseline_ties": int((before == 0).sum()),
        "edited_ties": int((after == 0).sum()),
        "by_baseline": {
            level + "_" + outcome: {
                **describe(conf & status),
                "edited_counts": {
                    tier + "_" + result: int((conf & status & strength & win).sum())
                    for tier, strength in [("high", edited_high), ("low", ~edited_high)]
                    for result, win in [
                        ("correct", edited_correct),
                        ("incorrect", ~edited_correct),
                    ]
                },
            }
            for level, conf in [("high", high), ("low", ~high)]
            for outcome, status in [("correct", correct), ("incorrect", ~correct)]
        },
        "accuracy": paired_evaluation(
            correct.tolist(), (after > 0).tolist(), split, trials
        ),
        "worst_declines": [
            pairs[i].model_dump()
            for i in np.argsort(delta, kind="stable")[:10]
            if delta[i] < 0
        ],
    }


class Presentation(BaseModel, extra="forbid"):
    answers: Options
    labels: Options
    scores: Annotated[list[Score], Field(min_length=2, max_length=32)]
    system: Name = "default"


class Question(BaseModel, extra="forbid"):
    item: Name
    correct: Name
    variants: Annotated[list[Presentation], Field(min_length=2, max_length=64)]


def _label_vs_last(rows):
    # Only count trials where these two hypotheses predict different choices.
    conflicts = Counter()
    chose_label = Counter()
    chose_last = Counter()
    for row in rows:
        for label in row["labels"][:-1]:
            conflicts[label] += 1
            if row["label"] == label:
                chose_label[label] += 1
            elif row["position"] == len(row["labels"]):
                chose_last[label] += 1
    return {
        label: {
            "n": count,
            "chose_label": chose_label[label],
            "chose_last": chose_last[label],
            "chose_other": count - chose_label[label] - chose_last[label],
        }
        for label, count in sorted(conflicts.items())
    }


def _preferences(rows):
    # Exclude ambiguous decisions rather than breaking ties by display order.
    unique = [r for r in rows if r["position"] is not None]
    opportunities = Counter(label for r in unique for label in r["labels"])
    selected = Counter(r["label"] for r in unique)
    positions = Counter(r["position"] for r in unique)
    n = len(unique)
    k = len(rows[0]["labels"])
    return {
        "n": len(rows),
        "ties": len(rows) - n,
        "label_vs_last": _label_vs_last(unique),
        "last_rate": positions[k] / n if n else None,
        "last_excess_over_uniform": positions[k] / n - 1 / k if n else None,
        "position_rates": [positions[i + 1] / n if n else None for i in range(k)],
        "labels": {
            label: {
                "offered": count,
                "chosen": selected[label],
                "rate": selected[label] / count,
            }
            for label, count in sorted(opportunities.items())
        },
        "strict_accuracy": sum(r["margin"] > 0 for r in rows) / len(rows),
        "mean_margin": sum(r["margin"] for r in rows) / len(rows),
    }


def _contrasts(pairs):
    valid = [(a, b) for a, b in pairs if a["position"] and b["position"]]
    comparable = [(a, b) for a, b in valid if set(a["labels"]) == set(b["labels"])]

    def agreement(key, subset):
        return (
            sum(a[key] == b[key] for a, b in subset) / len(subset) if subset else None
        )

    moved_last = [(a, b) for a, b in comparable if a["labels"][-1] != b["labels"][-1]]
    # Orient comparisons by the correct option's location, independent of input order.
    last_effect = [
        last["margin"] - other["margin"]
        for a, b in pairs
        if a["correct_last"] != b["correct_last"]
        for last, other in [(a, b) if a["correct_last"] else (b, a)]
    ]
    return {
        "pairs": len(pairs),
        "correct_last_pairs": len(last_effect),
        "margin_last_minus_nonlast": _distribution(last_effect),
        "decisive_pairs": len(valid),
        "semantic_stability": agreement("answer", valid),
        "position_stability": agreement("position", valid),
        "same_alphabet_pairs": len(comparable),
        "label_stability": agreement("label", comparable),
        "last_label_changed_pairs": len(moved_last),
        "chose_last_both": sum(
            a["position"] == b["position"] == len(a["labels"]) for a, b in moved_last
        ),
        "absolute_margin_shift": _distribution(
            [abs(a["margin"] - b["margin"]) for a, b in pairs]
        ),
    }


@validate_call
def answer_position_bias(
    questions: Annotated[list[Question], Field(min_length=1, max_length=1024)],
    uncertainty_gap: Threshold = 0.1,
) -> dict[str, object]:
    """Separate semantic choices, displayed labels and one-based positions across matched variants. Use a common option count and independently permute labels and content."""
    if sum(len(q.variants) for q in questions) > 4096 or len(
        {q.item for q in questions}
    ) != len(questions):
        raise ValueError("Use distinct items and at most 4096 presentations")
    k = len(questions[0].variants[0].answers)
    rows = []
    systems = defaultdict(list)
    uncertainty = defaultdict(list)
    pairs = defaultdict(list)
    for q in questions:
        answers = set(q.variants[0].answers)
        if len(answers) != k or q.correct not in answers:
            raise ValueError(
                "Expected unique answer identities including the correct answer"
            )
        group = []
        for v in q.variants:
            if not (
                len(v.scores)
                == len(v.answers)
                == len(v.labels)
                == len(set(v.labels))
                == k
                and set(v.answers) == answers
            ):
                raise ValueError(
                    "Align scores and unique labels with the same answer set and option count"
                )
            i = v.answers.index(q.correct)
            margin = v.scores[i] - max(v.scores[:i] + v.scores[i + 1 :])
            best, second = sorted(v.scores, reverse=True)[:2]
            j = v.scores.index(best) if best > second else None
            row = {
                "answers": v.answers,
                "labels": v.labels,
                "system": v.system,
                "margin": margin,
                "correct_last": i == k - 1,
                "position": None if j is None else j + 1,
                "label": None if j is None else v.labels[j],
                "answer": None if j is None else v.answers[j],
            }
            rows.append(row)
            systems[v.system].append(row)
            uncertainty[
                "uncertain" if best - second <= uncertainty_gap else "confident"
            ].append(row)
            group.append(row)
        for a, b in combinations(group, 2):
            same_order = a["answers"] == b["answers"]
            same_system = a["system"] == b["system"]
            if same_order and not same_system:
                kind = (
                    "system_change"
                    if a["labels"] == b["labels"]
                    else "system_and_label_change"
                )
            elif same_order and a["labels"] != b["labels"] and same_system:
                kind = "relabel_only"
            elif not same_order and a["labels"] == b["labels"] and same_system:
                kind = "reorder_only"
            elif (
                not same_order
                and same_system
                and dict(zip(a["answers"], a["labels"]))
                == dict(zip(b["answers"], b["labels"]))
            ):
                kind = "move_labeled_options"
            else:
                continue
            pairs[kind].append((a, b))
    if len(systems) > 16 or len({label for r in rows for label in r["labels"]}) > 128:
        raise ValueError("Limit to 16 label systems and 128 labels")
    contrasts = {
        key: _contrasts(pairs[key])
        for key in (
            "relabel_only",
            "reorder_only",
            "move_labeled_options",
            "system_change",
            "system_and_label_change",
        )
    }
    return {
        "questions": len(questions),
        "uncertainty_gap": uncertainty_gap,
        "overall": _preferences(rows),
        "by_system": {key: _preferences(values) for key, values in systems.items()},
        "by_uncertainty": {
            key: _preferences(values) for key, values in uncertainty.items()
        },
        "contrasts": contrasts,
        "interpretation": "Descriptive, weighted by presentations or pairs. Label vs last requires changed last labels within a matched alphabet. Balance semantic positions and verify on held-out items; not causal evidence.",
    }
