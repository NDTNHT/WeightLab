"""Generate replayable matched edits on one caller-supplied matrix slice."""

from typing import Annotated

import numpy as np
from pydantic import Field, validate_call

from .experiments import _fingerprint, digest
from .precision import Precision, round_edit

Number = Annotated[float, Field(strict=True, ge=-1e30, le=1e30, allow_inf_nan=False)]
Row = Annotated[list[Number], Field(min_length=1, max_length=512)]
Array = Annotated[list[Row], Field(min_length=1, max_length=512)]
Identifier = Annotated[str, Field(pattern="^[a-f0-9]{64}$")]
Outcomes = Annotated[dict[Identifier, Number], Field(min_length=2, max_length=128)]


def _array(rows):
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Ragged matrix")
    a = np.asarray(rows, dtype=float)
    if a.size > 16384 or np.any((a != 0) & (np.abs(a) < 1e-60)):
        raise ValueError("Use at most 16384 elements and nonzero magnitudes >= 1e-60")
    return a


def _basis(rng, n, rank):
    q, r = np.linalg.qr(rng.standard_normal((n, rank)))
    return q * np.sign(np.diag(r))


def _compare(target, outcomes, controls):
    if set(outcomes) != {c["id"] for c in controls}:
        raise ValueError("Provide one outcome for each generated control ID")
    scores = np.array(list(outcomes.values()))
    tail = int(np.sum(scores >= target))
    lower = int(np.sum(scores <= target))
    return {
        "target_outcome": target,
        "control_mean": float(scores.mean()),
        "target_minus_mean": float(target - scores.mean()),
        "control_p05_p50_p95": np.quantile(scores, [0.05, 0.5, 0.95]).tolist(),
        "at_least_target": tail,
        "at_most_target": lower,
        "ties": int(np.sum(scores == target)),
        "empirical_lower_tail": lower / len(scores),
        "plus_one_lower_tail": (lower + 1) / (len(scores) + 1),
        "empirical_upper_tail": tail / len(scores),
        "plus_one_upper_tail": (tail + 1) / (len(scores) + 1),
        "interpretation": "Higher is better. Descriptive comparison, not a calibrated significance test.",
    }


@validate_call
def random_control_distribution(
    location: Annotated[str, Field(min_length=1, max_length=512, pattern=r"\S")],
    base: Array,
    target_update: Array,
    count: Annotated[int, Field(strict=True, ge=2, le=128)] = 16,
    seed: Annotated[int, Field(strict=True, ge=0, le=2**32 - 1)] = 0,
    precision: Precision = "fp32",
    scale: Annotated[float, Field(strict=True, ge=1e-30, le=1e30)] | None = None,
    zero_point: Annotated[int, Field(strict=True, ge=-(2**31), le=2**31 - 1)] = 0,
    inputs: Array | None = None,
    candidates: Annotated[int, Field(strict=True, ge=1, le=64)] = 8,
    norm_tolerance: Annotated[float, Field(strict=True, ge=0, le=0.25)] = 0.02,
    target_outcome: Number | None = None,
    control_outcomes: Outcomes | None = None,
    evaluation_context: Annotated[
        str, Field(strict=True, max_length=512, pattern=r"\S")
    ]
    | None = None,
    experiment_id: Identifier | None = None,
    activation_abs_tolerance: Annotated[
        float, Field(strict=True, ge=0, allow_inf_nan=False)
    ]
    | None = None,
) -> dict[str, object]:
    """Sample seeded, rank- and norm-matched edits to one decoded slice. Optional calibration input rows minimize mean output disturbance mismatch. Set activation_abs_tolerance to require an absolute bound on the difference in mean L2 disturbance. Set evaluation_context to identify the dataset and metric. Return the experiment_id with external higher-is-better scores keyed by control ID; no inference or writes."""
    if activation_abs_tolerance is not None and inputs is None:
        raise ValueError("activation_abs_tolerance requires calibration inputs")
    if (target_outcome is None) != (control_outcomes is None):
        raise ValueError("Supply target_outcome and control_outcomes together")
    if control_outcomes is not None and experiment_id is None:
        raise ValueError("Supply the original experiment_id with outcomes")
    w, update = _array(base), _array(target_update)
    x = None if inputs is None else _array(inputs)
    if w.shape != update.shape or w.size < 2:
        raise ValueError("Match base and target shapes with at least two elements")
    if x is not None and x.shape[1] != w.shape[1]:
        raise ValueError("Input width must equal the slice column count")
    cost = w.size * count * candidates * (min(w.shape) + (0 if x is None else len(x)))
    if w.size * count > 65536 or cost > 100_000_000:
        raise ValueError("Reduce slice, inputs, count or candidates to fit work budget")

    edited, encoding = round_edit(w, w + update, precision, scale, zero_point)
    edited[edited == 0] = 0.0  # Do not count signed zeros as different edits.
    delta = edited - w
    size = float(np.linalg.norm(delta))
    if not size:
        raise ValueError("Target is zero or rounded away")
    rank = int(np.linalg.matrix_rank(update))
    realized_rank = int(np.linalg.matrix_rank(delta))
    spectrum = np.linalg.svd(update, compute_uv=False)[:rank]
    h, width = w.shape

    def disturbance(change):
        if x is None:
            return None
        return float(np.linalg.norm(x @ change.T, axis=1).mean())

    target_activation = disturbance(delta)
    rng = np.random.default_rng(seed)
    seen = {digest(edited, wide=True)}
    controls = []
    for index in range(count):
        best = None
        rows_first = rng.random() < 0.5
        for trial in range(candidates):
            # Dense rotations often inflate rank after rounding. Coordinate
            # bases on one side bound the rank of the realized edit as well.
            left = _basis(rng, h, rank)
            right = _basis(rng, width, rank)
            method = "dense"
            if trial % 3 and realized_rank == rank and rank < min(w.shape):
                use_rows = (trial % 3 == 1) == rows_first
                basis = left if use_rows else right
                basis.fill(0)
                basis[rng.choice(len(basis), rank, replace=False), np.arange(rank)] = 1
                method = "random_rows" if use_rows else "random_columns"
            proposal = (left * spectrum) @ right.T
            try:
                values, _ = round_edit(
                    w, w + proposal, precision, encoding["scale"], zero_point
                )
            except ValueError:
                # The shared scale can make a particular direction overflow.
                continue
            change = values - w
            norm = float(np.linalg.norm(change))
            error = abs(norm - size) / size
            if error > norm_tolerance or np.linalg.matrix_rank(change) != realized_rank:
                continue
            values[values == 0] = 0.0
            key = digest(values, wide=True)
            if key in seen:
                continue
            activation = disturbance(change)
            gap = None if x is None else abs(activation - target_activation)
            score = (gap or 0, error)
            if best is None or score < best[0]:
                best = (
                    score,
                    {
                        "id": key,
                        "method": method,
                        "rank": realized_rank,
                        "norm": norm,
                        "relative_norm_error": error,
                        "mean_activation_l2": activation,
                        "activation_abs_error": gap,
                        "replacement": values.tolist(),
                    },
                )
            if x is None:
                break
        if best is None:
            raise ValueError(
                f"No distinct rank/norm match for control {index}; increase candidates or precision"
            )
        if (
            activation_abs_tolerance is not None
            and best[0][0] > activation_abs_tolerance
        ):
            raise ValueError(
                f"Control {index} exceeds activation_abs_tolerance "
                f"(best absolute error {best[0][0]:.6g}); increase candidates or tolerance"
            )
        seen.add(best[1]["id"])
        controls.append(best[1])
    settings = {
        "evaluation_context": evaluation_context,
        "location": location,
        "shape": list(w.shape),
        "base_sha256": digest(w, wide=True),
        "seed": seed,
        "count": count,
        "candidates": candidates,
        "norm_tolerance": norm_tolerance,
        "encoding": encoding,
    }
    # Keep prior experiment IDs replayable when matching is best-effort.
    if activation_abs_tolerance is not None:
        settings["activation_abs_tolerance"] = activation_abs_tolerance
    target_id = digest(edited, wide=True)
    expected_id = _fingerprint(
        {
            "schema": "weightlab.random-controls.v1",
            **settings,
            "target_update": digest(update, wide=True),
            "inputs": None if x is None else digest(x, wide=True),
            "target": target_id,
            "controls": [control["id"] for control in controls],
        }
    )
    if experiment_id is not None and experiment_id != expected_id:
        raise ValueError(
            "Mismatched experiment ID: check settings and evaluation context"
        )
    return {
        **settings,
        "experiment_id": expected_id,
        "target": {
            "id": target_id,
            "replacement": edited.tolist(),
            "requested_rank": rank,
            "rank": realized_rank,
            "norm": size,
            "mean_activation_l2": target_activation,
        },
        "controls": controls,
        "comparison": None
        if control_outcomes is None
        else _compare(target_outcome, control_outcomes, controls),
    }
