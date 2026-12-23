"""CPU analyses on bounded, caller-aligned observations from an inference run."""

from collections import Counter
from itertools import combinations
from math import log, log10, sqrt
from statistics import NormalDist
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, StrictBool, validate_call

Scores = Annotated[list[StrictBool], Field(min_length=1, max_length=4096)]
Split = Literal["calibration", "development", "test"]
Name = Annotated[str, Field(min_length=1, max_length=96)]
Matrix = Annotated[
    list[Annotated[list[float], Field(min_length=1, max_length=262144)]],
    Field(min_length=1, max_length=262144),
]
Top = Annotated[int, Field(ge=1, le=32, strict=True)]
Groups = Annotated[list[Name], Field(min_length=1, max_length=262144)]
Trials = Annotated[int, Field(ge=1, le=1_000_000, strict=True)]
# A reporting guardrail, not a guarantee of normality or tail accuracy.
MIN_NORMAL_UNITS = 30


def _matrix(rows: Matrix) -> np.ndarray:
    if not rows or not rows[0] or len(rows) * len(rows[0]) > 262144:
        raise ValueError("Provide a nonempty matrix with at most 262144 entries")
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Ragged matrix")
    x = np.asarray(rows, dtype=float)
    if not np.isfinite(x).all() or np.abs(x).max() > 1e30:
        raise ValueError("Invalid or excessive activation magnitude")
    return x


def _aligned(rows: Matrix, shape: tuple) -> np.ndarray:
    x = _matrix(rows)
    if x.shape != shape:
        raise ValueError("Observations must have the same shape and order")
    return x


@validate_call
def activation_summary(
    activations: Matrix, top: Top = 8, reference: Matrix | None = None
) -> dict[str, object]:
    """Summarize [observations, features] and optional change from aligned reference rows."""
    x = _matrix(activations)
    norms = np.linalg.norm(x, axis=1)
    rms = np.sqrt(np.mean(x**2, axis=0))
    result = {
        "shape": list(x.shape),
        "mean_l2": float(norms.mean()),
        "peak_l2": float(norms.max()),
        "zero_fraction": float(np.mean(x == 0)),
        "features_by_rms": [
            {
                "feature": int(i),
                "rms": float(rms[i]),
                "mean": float(x[:, i].mean()),
                "variance": float(x[:, i].var()),
                "nonzero_fraction": float(np.mean(x[:, i] != 0)),
            }
            for i in np.argsort(-rms, kind="stable")[:top]
        ],
    }
    if reference is not None:
        base = _aligned(reference, x.shape)
        result["mean_change_l2"] = float(np.linalg.norm(x - base, axis=1).mean())
        result["mean_reference_l2"] = float(np.linalg.norm(base, axis=1).mean())
    return result


@validate_call
def behavioral_contrast(
    success: Matrix,
    failure: Matrix,
    top: Top = 8,
    groups: Groups | None = None,
    trials: Trials = 1,
) -> dict[str, object]:
    """Compare matched success/failure rows. Match difficulty, length, domain and position externally. Group correlated rows by prompt ID. Trials counts planned contrasts including this one."""
    return activation_contrast(success, failure, top, groups, trials)


@validate_call
def activation_contrast(
    observed: Matrix,
    reference: Matrix,
    top: Top = 8,
    groups: Groups | None = None,
    trials: Trials = 1,
) -> dict[str, object]:
    """Subtract aligned reference rows. Supply one group ID per row for correlated tokens. Group means get equal weight. Trials counts planned contrasts including this one."""
    x = _matrix(observed)
    diff = x - _aligned(reference, x.shape)
    pairs, d = diff.shape
    if groups is not None:
        if len(groups) != pairs or any(not label.strip() for label in groups):
            raise ValueError("Supply one nonblank group ID per matched pair")
        codes = {key: i for i, key in enumerate(dict.fromkeys(groups))}
        ids = np.array([codes[key] for key in groups])
        counts = np.bincount(ids)
        # Center each group on its first difference so that constant groups
        # with different row counts have exactly the same floating-point mean.
        _, first = np.unique(ids, return_index=True)
        origins = diff[first]
        totals = np.zeros_like(origins)
        np.add.at(totals, ids, diff - origins[ids])
        diff = origins + totals / counts[:, None]
    n = len(diff)
    if n < 2:
        raise ValueError(
            "Need at least two matched pairs in distinct independent units"
        )
    # Rescale before squaring to avoid underflow for tiny finite inputs.
    scale = np.max(np.abs(diff), axis=0)
    scaled = diff / np.where(scale > 0, scale, 1.0)
    center = scaled.mean(axis=0)
    spread = scaled.std(axis=0, ddof=1)
    mean = center * scale
    # Use the lower tail directly to avoid cancellation in 1 - alpha.
    family = d * trials
    critical = -NormalDist().inv_cdf(0.025 / family)
    half = critical * spread / sqrt(n) * scale
    descriptive = n < MIN_NORMAL_UNITS
    return {
        "pairs": pairs,
        "independent_units": n,
        "unit": "equal-weight group mean" if groups is not None else "matched row",
        "trials": trials,
        "features_tested": d,
        "bonferroni_tests": family,
        "interval_method": "descriptive_only"
        if descriptive
        else "approximate_normal_bonferroni",
        "evidence": (
            "Association only. Independence of units and correct pairing are caller assumptions. "
            "Group correlated tokens by prompt or document. Constant differences have undefined standardized effects and intervals. "
            + (
                f"Fewer than {MIN_NORMAL_UNITS} units. Treat effects as descriptive. Intervals withheld."
                if descriptive
                else "Approximate simultaneous 95% intervals cover all features and prespecified contrasts. "
                "Heavy tails, many comparisons or adaptive selection may invalidate coverage. Confirm on fresh units."
            )
        ),
        "features_by_absolute_mean_difference": [
            {
                "feature": int(i),
                "mean_difference": float(mean[i]),
                "paired_d": float(center[i] / spread[i]) if spread[i] else None,
                "approx_ci95": [float(mean[i] - half[i]), float(mean[i] + half[i])]
                if spread[i] and not descriptive
                else None,
            }
            for i in np.argsort(-np.abs(mean), kind="stable")[:top]
        ],
    }


def _routes(p: np.ndarray, k: int) -> np.ndarray:
    if np.any((p < 0) | (p > 1)) or not np.allclose(
        p.sum(axis=1), 1, atol=1e-5, rtol=0
    ):
        raise ValueError("Each full router probability row must sum to one")
    return np.argsort(-p, axis=1, kind="stable")[:, :k]


@validate_call
def routing_summary(
    probabilities: Matrix, k: Top, reference: Matrix | None = None, top: Top = 8
) -> dict[str, object]:
    """Analyze full [tokens, experts] probabilities before top-k truncation. Ties favor lower IDs."""
    p = _matrix(probabilities)
    n, width = p.shape
    if k > width:
        raise ValueError("k exceeds expert count")
    ids = _routes(p, k)
    freq = np.bincount(ids.ravel(), minlength=width)
    pairs = Counter(
        pair for row in np.sort(ids, axis=1).tolist() for pair in combinations(row, 2)
    )
    positive = p[p > 0]
    result = {
        "tokens": n,
        "experts": width,
        "k": k,
        "tie_break": "lower expert ID first",
        "mean_entropy_nats": float(-np.sum(positive * np.log(positive)) / n),
        "active_experts": int(np.count_nonzero(freq)),
        "top_experts": [
            {
                "expert": int(i),
                "selected": int(freq[i]),
                "token_fraction": float(freq[i] / n),
                "mean_probability": float(p[:, i].mean()),
            }
            for i in np.argsort(-freq, kind="stable")[:top]
            if freq[i]
        ],
        "coactivation": [
            {"pair": list(pair), "tokens": count}
            for pair, count in pairs.most_common(top)
        ],
    }
    if k < width:
        ordered = np.sort(p, axis=1)
        margin = ordered[:, -k] - ordered[:, -k - 1]
        result["mean_selection_margin"] = float(margin.mean())
        result["cutoff_tie_fraction"] = float((margin == 0).mean())
    if reference is not None:
        base = _aligned(reference, p.shape)
        previous = _routes(base, k)
        changed = np.any(np.sort(previous, axis=1) != np.sort(ids, axis=1), axis=1)
        result["changed_set_fraction"] = float(changed.mean())
        result["mean_total_variation"] = float(np.abs(base - p).sum() / (2 * n))
    return result


def _paired(baseline: Scores, edited: Scores, trials: int = 1) -> dict[str, object]:
    n = len(baseline)
    if len(edited) != n:
        raise ValueError("Align scores on exactly the same examples")
    counts = Counter(zip(baseline, edited))
    gains, losses = counts[False, True], counts[True, False]
    m = gains + losses
    # Exact two-sided McNemar test. Keep the binomial tail in integers until division.
    term = tail = 1
    for j in range(1, min(gains, losses) + 1):
        term = term * (m - j + 1) // j
        tail += term
    delta = (gains - losses) / n
    # Paired differences are in [-1,1]. Hoeffding plus union bound across trials.
    half = sqrt(2 * log(40 * trials) / n)
    numerator = 2 * trials * tail
    denominator = 1 << m
    p = min(1.0, numerator / denominator)
    return {
        "n": n,
        "baseline_accuracy": sum(baseline) / n,
        "edited_accuracy": sum(edited) / n,
        "repaired": gains,
        "regressed": losses,
        "both_correct": counts[True, True],
        "both_wrong": counts[False, False],
        "delta": delta,
        "hoeffding_ci95": [max(-1.0, delta - half), min(1.0, delta + half)],
        "mcnemar_p_adjusted": p,
        "mcnemar_p_underflow": p == 0.0,
        "mcnemar_log10_p_adjusted": (
            log10(numerator) - m * log10(2) if numerator < denominator else 0.0
        ),
    }


@validate_call
def paired_evaluation(
    baseline: Scores,
    edited: Scores,
    split: Split,
    trials: Trials = 1,
) -> dict[str, object]:
    """Compare independently graded booleans in identical item order. Supply total prespecified comparisons for Bonferroni correction."""
    return {
        "split": split,
        "trials": trials,
        **_paired(baseline, edited, trials),
        "assumptions": "Independent item pairs and fixed candidates. Adaptive search needs fresh held-out confirmation.",
    }


@validate_call
def expert_interaction(
    baseline: Scores, a: Scores, b: Scores, both: Scores, split: Split
) -> dict[str, object]:
    """Compute the factorial accuracy interaction for two interventions on identical examples."""
    if not len(a) == len(b) == len(both) == len(baseline):
        raise ValueError("Align all four runs")
    deltas = np.array(both, dtype=int) - np.array(a) - np.array(b) + np.array(baseline)
    return {
        "split": split,
        "n": len(a),
        "interaction": float(deltas.mean()),
        "delta_a": (sum(a) - sum(baseline)) / len(a),
        "delta_b": (sum(b) - sum(baseline)) / len(b),
        "delta_both": (sum(both) - sum(baseline)) / len(both),
        "negative_items": int((deltas < 0).sum()),
        "positive_items": int((deltas > 0).sum()),
    }


@validate_call
def rank_candidates(
    baseline: Scores,
    candidates: Annotated[dict[Name, Scores], Field(min_length=1, max_length=32)],
    domains: Annotated[list[Name], Field(min_length=1, max_length=4096)],
    split: Literal["calibration", "development"],
    max_domain_drop: Annotated[float, Field(ge=0, le=1)] = 0.0,
) -> dict[str, object]:
    """Rank a fixed grid of graded candidates under a worst-domain regression limit. Preserve test data for confirmation."""
    if len(domains) != len(baseline):
        raise ValueError("Supply a domain for every item")
    sizes = Counter(domains)
    ranked = []
    for name, scores in candidates.items():
        metrics = _paired(baseline, scores, len(candidates))
        differences = Counter()
        for domain, old, new in zip(domains, baseline, scores):
            differences[domain] += new - old
        worst = min(sizes, key=lambda d: differences[d] / sizes[d])
        delta = differences[worst] / sizes[worst]
        ranked.append(
            {
                "name": name,
                **metrics,
                "worst_domain": worst,
                "worst_delta": delta,
                "eligible": delta >= -max_domain_drop and metrics["delta"] > 0,
            }
        )
    ranked.sort(
        key=lambda row: (
            not row["eligible"],
            -row["delta"],
            row["regressed"],
            row["name"],
        )
    )
    return {
        "split": split,
        "ranking": ranked,
        "comparisons": len(candidates),
        "next_step": "Re-evaluate a frozen candidate on untouched items. This ranking is exploratory.",
    }


ANALYSIS_TOOLS = [activation_summary, activation_contrast, routing_summary]
EVALUATION_TOOLS = [
    behavioral_contrast,
    paired_evaluation,
    expert_interaction,
    rank_candidates,
]
TOOLS = ANALYSIS_TOOLS + EVALUATION_TOOLS
