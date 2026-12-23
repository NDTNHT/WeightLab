"""Bounded CPU analyses. Matrices use [output, input], observations use [token, input]."""

import numpy as np


def _array(value, *, vector=False):
    a = np.asarray(value)
    if a.ndim not in ((1, 2) if vector else (2,)) or not a.size:
        raise ValueError(
            "Expected a nonempty matrix" + (" or vector" if vector else "")
        )
    if a.size > 4_194_304 or np.iscomplexobj(a):
        raise ValueError("Select at most 4,194,304 real elements")
    return np.asarray(a, dtype=np.float64)


def _finite(a):
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite values cannot be analyzed here")
    if np.max(np.abs(a)) > 1e50:
        raise ValueError("Values exceed supported numerical range")
    return a


def _norms(a, axis):
    norms = np.linalg.norm(a, axis=axis)
    top = np.argsort(-norms, kind="stable")[:5]
    return {
        "min": float(norms.min()),
        "mean": float(norms.mean()),
        "max": float(norms.max()),
        "largest_indices": top.tolist(),
        "largest_norms": norms[top].tolist(),
    }


def stats(a):
    """Population moments, sparsity and coordinate strengths on an exact slice."""
    a = _array(a, vector=True)
    report = {
        "shape": list(a.shape),
        "elements": a.size,
        "nonfinite": int((~np.isfinite(a)).sum()),
    }
    if report["nonfinite"]:
        # Avoid silently dropping corrupt entries or treating them as zero.
        return report
    _finite(a)
    mag = np.abs(a)
    sd = float(a.std())
    report.update(
        mean=float(a.mean()),
        std=sd,
        median_abs=float(np.median(mag)),
        max_abs=float(mag.max()),
        max_abs_index=[int(i) for i in np.unravel_index(mag.argmax(), a.shape)],
        frobenius_norm=float(np.linalg.norm(a)),
        zero_fraction=float(np.mean(a == 0)),
        near_zero_fraction_1e_6=float(np.mean(mag <= 1e-6)),
        skewness=None,
        excess_kurtosis=None,
        beyond_3sigma_fraction=0.0,
    )
    if sd:
        z = (a - a.mean()) / sd
        report.update(
            skewness=float(np.mean(z**3)),
            excess_kurtosis=float(np.mean(z**4) - 3),
            beyond_3sigma_fraction=float(np.mean(np.abs(z) > 3)),
        )
    if a.ndim == 2:
        report.update(row_norms=_norms(a, 1), column_norms=_norms(a, 0))
    return report


def _svd(a, k, *, vectors):
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 64:
        raise ValueError("k must be in 1..64")
    if min(a.shape) > 2048 or max(a.shape) > 65536:
        raise ValueError(
            "Select an SVD region with short axis <=2048 and long axis <=65536"
        )
    return np.linalg.svd(a, full_matrices=False, compute_uv=vectors)


def _rank(a, s):
    return int(np.count_nonzero(s > s[0] * max(a.shape) * np.finfo(float).eps))


def cutoff_diagnostic(s, dimension, *, full_dimension=None):
    """Assess separation at the actual retained dimension, relative to sigma_1."""
    if full_dimension is None:
        full_dimension = len(s)
    threshold = 1e-5
    result = {
        "dimension": dimension,
        "gap": None,
        "gap_over_spectral_norm": None,
        "relative_threshold": threshold,
        "near_tie": None,
    }
    if not dimension or not s[0]:
        result["status"] = "no_nonzero_subspace"
    elif dimension >= full_dimension:
        result["status"] = "full_dimension"
    elif dimension >= len(s):
        result["status"] = "next_value_unavailable"
    else:
        gap = float(s[dimension - 1] - s[dimension])
        relative = gap / float(s[0])
        result.update(
            gap=gap,
            gap_over_spectral_norm=relative,
            near_tie=relative <= threshold,
            status="near_tie" if relative <= threshold else "separated",
        )
    return result


_GAP_WARNING = (
    "Nearly tied singular values straddle the cutoff. Small changes can rotate "
    "the retained subspace sharply. Compare the entire cluster before interpreting angles."
)


def spectrum(a, k=10):
    """Exact thin SVD. Entropy and effective rank use normalized squared singular values."""
    a = _finite(_array(a))
    s = _svd(a, k, vectors=False)
    rank = _rank(a, s)
    energy = (s / s[0]) ** 2 if rank else np.zeros_like(s)
    stable = float(energy.sum())
    if stable:
        energy /= stable
    p = energy[energy > 0]
    entropy = float(-np.sum(p * np.log(p)))
    cumulative = energy.cumsum()
    cutoff = cutoff_diagnostic(s, min(k, rank))
    return {
        "shape": list(a.shape),
        "singular_values": s[:k].tolist(),
        "cutoff": cutoff,
        "warnings": [_GAP_WARNING] if cutoff["near_tie"] else [],
        "leading_gaps": (-np.diff(s[: k + 1])).tolist(),
        "spectral_norm": float(s[0]),
        "numerical_rank": rank,
        "stable_rank": stable,
        "energy_entropy_nats": entropy,
        "effective_rank": float(np.exp(entropy)) if rank else 0.0,
        "condition_number": float(s[0] / s[-1]) if rank == len(s) else None,
        "tail_energy_fraction": float(energy[k:].sum()),
        "components_for_energy": {
            str(percent): int(np.searchsorted(cumulative, percent / 100)) + 1
            if rank
            else 0
            for percent in (50, 90, 95, 99)
        },
    }


def _cosine(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if not na or not nb:
        return None
    return float(np.clip(np.vdot(a / na, b / nb), -1, 1))


def _distance(a, b):
    norm = float(np.linalg.norm(a))
    delta = b - a
    distance = float(np.linalg.norm(delta))
    relative = distance / norm if norm else None
    return {
        "cosine": _cosine(a, b),
        "frobenius_distance": distance,
        "relative_error": relative
        if relative is not None and np.isfinite(relative)
        else None,
        "rmse": float(np.sqrt(np.mean(delta**2))),
        "max_abs_error": float(np.max(np.abs(delta))),
    }


def _overlap(left, right):
    if not left.shape[1]:
        return {"mean_squared_cosine": None, "principal_angles_degrees": []}
    cos = np.clip(np.linalg.svd(left.T @ right, compute_uv=False), 0, 1)
    return {
        "mean_squared_cosine": float(np.mean(cos**2)),
        "principal_angles_degrees": np.degrees(np.arccos(cos)).tolist(),
    }


def _batch(inputs, matrix):
    x = np.atleast_2d(_finite(_array(inputs, vector=True)))
    if x.shape[1] != matrix.shape[1]:
        raise ValueError("Input width must match matrix columns")
    if len(x) > 256 or len(x) * matrix.shape[0] > 1_048_576:
        raise ValueError("Use at most 256 tokens and 1,048,576 output elements")
    return x


def compare(a, b, k=10, inputs=None):
    """Compare candidate b to reference a on weights and optional shared observations."""
    a, b = _finite(_array(a)), _finite(_array(b))
    if a.shape != b.shape:
        raise ValueError("Matrix shapes must agree")
    x = _batch(inputs, a) if inputs is not None else None
    ua, sa, va = _svd(a, k, vectors=True)
    ub, sb, vb = _svd(b, k, vectors=True)
    r = min(k, _rank(a, sa), _rank(b, sb))
    cutoffs = {
        "reference": cutoff_diagnostic(sa, r),
        "candidate": cutoff_diagnostic(sb, r),
    }
    result = {
        "shape": list(a.shape),
        "cutoff": cutoffs,
        "warnings": [_GAP_WARNING]
        if any(c["near_tie"] for c in cutoffs.values())
        else [],
        "weights": _distance(a, b),
        "singular_values": _distance(sa, sb),
        "subspace_dimension": r,
        "input_subspace": _overlap(va[:r].T, vb[:r].T),
        "output_subspace": _overlap(ua[:, :r], ub[:, :r]),
    }
    if x is not None:
        result["outputs"] = _distance(_finite(x @ a.T), _finite(x @ b.T))
        result["tokens"] = len(x)
    return result


def replay(gate, up, down, inputs, neuron=None, factor=1.0, other_inputs=None):
    """Scale a SwiGLU feature or the full expert. A donor replaces one feature before scaling."""
    gate, up, down = (_finite(_array(m)) for m in (gate, up, down))
    if gate.shape != up.shape or down.shape != gate.T.shape:
        raise ValueError(
            "Expected gate/up [intermediate, hidden] and down [hidden, intermediate]"
        )
    if neuron is not None and (
        isinstance(neuron, bool)
        or not isinstance(neuron, int)
        or not 0 <= neuron < len(gate)
    ):
        raise ValueError("Neuron index out of range")
    if not np.isfinite(factor) or abs(factor) > 100:
        raise ValueError("Use a finite factor in [-100, 100]")
    if other_inputs is not None and neuron is None:
        raise ValueError("Select a neuron to patch")
    x = _batch(inputs, gate)
    if x.size > 1_048_576:
        raise ValueError("Use at most 1,048,576 output elements")

    def activate(batch):
        g = _finite(batch @ gate.T)
        silu = g * np.exp(-np.logaddexp(0, -g))
        return _finite(silu * (batch @ up.T))

    features = activate(x)
    baseline = _finite(features @ down.T)
    edited = features.copy()
    if other_inputs is not None:
        donor = _batch(other_inputs, gate)
        if donor.shape != x.shape:
            raise ValueError("Donor tokens must be aligned with input tokens")
        edited[:, neuron] = activate(donor)[:, neuron]
    edited[:, slice(None) if neuron is None else neuron] *= factor
    output = _finite(_finite(edited) @ down.T)
    result = {
        "scope": "isolated_swiglu",
        "tokens": len(x),
        "neuron": neuron,
        "factor": float(factor),
        "patched": other_inputs is not None,
        "activation_norm": float(np.linalg.norm(features)),
        "edited_activation_norm": float(np.linalg.norm(edited)),
        "output_norm": float(np.linalg.norm(baseline)),
        "edited_output_norm": float(np.linalg.norm(output)),
        "outputs": _distance(baseline, output),
        "output_preview": output[0, :8].tolist(),
        "baseline_preview": baseline[0, :8].tolist(),
    }
    if neuron is not None:
        result["feature_preview"] = features[:8, neuron].tolist()
        result["edited_feature_preview"] = edited[:8, neuron].tolist()
    if len(gate) > 1:
        # Preserve the intervention's per-token L2 magnitude along one random feature direction.
        direction = np.random.default_rng(0).standard_normal(len(gate))
        if neuron is not None:
            direction[neuron] = 0.0
        direction /= np.linalg.norm(direction)
        control = (
            features
            + np.linalg.norm(edited - features, axis=1, keepdims=True) * direction
        )
        result["matched_random_control"] = {
            "seed": 0,
            "outputs": _distance(baseline, _finite(control @ down.T)),
        }
    return result
