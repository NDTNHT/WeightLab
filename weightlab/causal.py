"""Matched semantic margins from externally executed interventions."""

from itertools import combinations
from typing import Annotated

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictBool, validate_call

from .behavior import Name, Split

Margin = Annotated[float, Field(strict=True, ge=-1e12, le=1e12, allow_inf_nan=False)]


class Outcome(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    item: Name
    baseline: Margin
    control: Margin


class PatchOutcome(Outcome):
    donor: Margin
    patched: Margin
    identity: Margin | None = None
    reverse: Margin | None = None


class ExpertOutcome(Outcome):
    weakened: Margin
    strengthened: Margin
    selected: StrictBool
    condition: Name = "all"


def _columns(rows, *keys):
    if len({r.item for r in rows}) != len(rows):
        raise ValueError("Unique item IDs required within a condition")
    result = []
    for key in keys:
        values = [getattr(r, key) for r in rows]
        if None in values and any(v is not None for v in values):
            raise ValueError(f"Supply {key} for all items or none")
        result.append(None if values[0] is None else np.asarray(values))
    return result


def _effect(before, after):
    d = after - before
    return {
        "mean_delta": float(d.mean()),
        "min_median_max": np.quantile(d, [0, 0.5, 1]).tolist(),
        "improved": int((d > 0).sum()),
        "worsened": int((d < 0).sum()),
        "repaired": int(((before <= 0) & (after > 0)).sum()),
        "regressed": int(((before > 0) & (after <= 0)).sum()),
        "ties_after": int((after == 0).sum()),
    }


@validate_call
def counterfactual_patch(
    target: Name,
    rows: Annotated[list[PatchOutcome], Field(min_length=1, max_length=4096)],
    split: Split,
) -> dict[str, object]:
    """Analyze external clean-to-recipient activation patches versus unrelated donors. Supply correct-minus-best-other margins; ties are not successes."""
    base, clean, patch, ctrl, identity, reverse = _columns(
        rows, "baseline", "donor", "patched", "control", "identity", "reverse"
    )
    eligible = (base <= 0) & (clean > 0)
    n = int(eligible.sum())
    gap = float((clean[eligible] - base[eligible]).sum())
    restored = int((eligible & (patch > 0)).sum())
    control_restored = int((eligible & (ctrl > 0)).sum())
    both = int((eligible & (patch > 0) & (ctrl > 0)).sum())
    identity_flip = None if identity is None else (base > 0) != (identity > 0)
    return {
        "target": target,
        "split": split,
        "n": len(rows),
        "patch_vs_baseline": _effect(base, patch),
        "control_vs_baseline": _effect(base, ctrl),
        "patch_vs_control": _effect(ctrl, patch),
        "identity_max_abs_drift": None
        if identity is None
        else float(np.max(abs(identity - base))),
        "reverse_vs_donor": None if reverse is None else _effect(clean, reverse),
        "eligible": n,
        "restored": restored,
        "restoration_rate": restored / n if n else None,
        "control_restored": control_restored,
        "control_restoration_rate": control_restored / n if n else None,
        "restored_only_by_patch": restored - both,
        "restored_only_by_control": control_restored - both,
        "restored_by_both": both,
        "restored_by_neither": n - restored - control_restored + both,
        "net_restoration_rate": (restored - control_restored) / n if n else None,
        "eligible_patch_vs_control": _effect(ctrl[eligible], patch[eligible])
        if n
        else None,
        "identity_decision_flips": None
        if identity_flip is None
        else int(identity_flip.sum()),
        "restored_with_identity_flip": None
        if identity_flip is None
        else int((eligible & (patch > 0) & identity_flip).sum()),
        "gap_fraction_recovered": float((patch[eligible] - base[eligible]).sum()) / gap
        if gap > 1e-12 * n
        else None,
        "interpretation": "Descriptive; exclude donor leakage and identity drift. Recovery does not establish a unique mechanism.",
    }


def _matched_conditions(groups):
    """Keep changes in routing coverage separate from changes in usefulness."""
    indexed = {name: {r.item: r for r in rows} for name, rows in groups.items()}
    reports = []
    for left, right in combinations(sorted(indexed), 2):
        a, b = indexed[left], indexed[right]
        common = sorted(a.keys() & b.keys())
        if not common:
            continue
        both = [k for k in common if a[k].selected and b[k].selected]
        report = {
            "first": left,
            "second": right,
            "matched_items": len(common),
            "routed_both": len(both),
            "routed_first_only": sum(a[k].selected for k in common) - len(both),
            "routed_second_only": sum(b[k].selected for k in common) - len(both),
            "effects": {},
        }
        if both:
            for edit in ("weakened", "strengthened", "control"):
                # Positive always means that the intact expert helped relative
                # to the specified counterfactual, including stronger output.
                x, y = (
                    np.array([g[k].baseline - getattr(g[k], edit) for k in both])
                    for g in (a, b)
                )
                report["effects"]["baseline_minus_" + edit] = {
                    "mean_first": float(x.mean()),
                    "mean_second": float(y.mean()),
                    "mean_change": float((y - x).mean()),
                    "helpful_to_harmful": int(((x > 0) & (y < 0)).sum()),
                    "harmful_to_helpful": int(((x < 0) & (y > 0)).sum()),
                }
        reports.append(report)
    return reports


@validate_call
def expert_causal_contribution(
    expert: Name,
    rows: Annotated[list[ExpertOutcome], Field(min_length=1, max_length=4096)],
    split: Split,
    weak_factor: Annotated[float, Field(strict=True, ge=0, lt=1)] = 0.0,
    strong_factor: Annotated[float, Field(strict=True, gt=1, le=16)] = 1.5,
) -> dict[str, object]:
    """Analyze external weakened, strengthened and matched-replacement expert margins by condition. Positive baseline-minus-weakened suggests helpful output on routed items."""
    groups = {}
    for r in rows:
        groups.setdefault(r.condition, []).append(r)
    if len(groups) > 32:
        raise ValueError("At most 32 conditions")
    reports = []
    for name, items in groups.items():
        b, w, s, c, mask = _columns(
            items, "baseline", "weakened", "strengthened", "control", "selected"
        )
        count = int(mask.sum())
        reports.append(
            {
                "condition": name,
                "n": len(items),
                "selected": count,
                "selection_rate": count / len(items),
                "unselected_drift_count": int(
                    (~mask & ((b != w) | (b != s) | (b != c))).sum()
                ),
                "routed_effects": {
                    "weakened_vs_baseline": _effect(b[mask], w[mask]),
                    "strengthened_vs_baseline": _effect(b[mask], s[mask]),
                    "replacement_vs_baseline": _effect(b[mask], c[mask]),
                    "mean_baseline_minus_weakened": float((b[mask] - w[mask]).mean()),
                    "mean_baseline_minus_replacement": float(
                        (b[mask] - c[mask]).mean()
                    ),
                }
                if count
                else None,
            }
        )
    return {
        "expert": expert,
        "split": split,
        "weak_factor": weak_factor,
        "strong_factor": strong_factor,
        "conditions": reports,
        "matched_conditions": _matched_conditions(groups),
        "interpretation": "Descriptive routed effects; check unselected drift and routing changes. Small effects need not mean redundancy.",
    }
