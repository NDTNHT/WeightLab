"""Matched decoder-block diagnostics on caller-supplied residual states."""

import hashlib
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, validate_call

Number = Annotated[float, Field(strict=True, ge=-1e30, le=1e30, allow_inf_nan=False)]
Vector = Annotated[list[Number], Field(min_length=1, max_length=32768)]
Batch = Annotated[list[Vector], Field(min_length=1, max_length=1024)]
States = Annotated[list[Batch], Field(min_length=1, max_length=256)]
Block = Annotated[int, Field(strict=True, ge=0, le=65535)]
Blocks = Annotated[list[Block], Field(min_length=1, max_length=256)]
Name = Annotated[str, Field(min_length=1, max_length=96, pattern=r"\S")]
Names = Annotated[list[Name], Field(min_length=1, max_length=1024)]
Options = Annotated[list[Name], Field(min_length=2, max_length=32)]
Mappings = Annotated[list[Options], Field(min_length=1, max_length=1024)]
Head = Annotated[list[Vector], Field(min_length=2, max_length=32)]


CaptureName = Annotated[
    str,
    Field(strict=True, min_length=1, max_length=512, pattern=r"^[^/\\:\x00-\x1f]+$"),
]
Normalization = Literal["rmsnorm", "layernorm"]
Epsilon = Annotated[float, Field(strict=True, ge=1e-15, le=1)]


def _axes(blocks, item_ids, width):
    if blocks != sorted(set(blocks)):
        raise ValueError("Block IDs must be strictly increasing")
    if len(set(item_ids)) != len(item_ids):
        raise ValueError("Provide one pair per unique item ID")
    if not 1 <= width <= 32768:
        raise ValueError("Expected 1 to 32768 features")
    if len(blocks) * len(item_ids) * width > 2_000_000:
        raise ValueError("At most 2 million state entries per condition")


def _paired(blocks, item_ids, clean, variant):
    width = len(clean[0][0])
    _axes(blocks, item_ids, width)
    for states in (clean, variant):
        if len(states) != len(blocks) or any(
            len(batch) != len(item_ids) or any(len(row) != width for row in batch)
            for batch in states
        ):
            raise ValueError("Align both state tensors as [blocks, items, features]")
    return np.asarray(clean), np.asarray(variant)


def _unit(x):
    # Scale before squaring to avoid underflow on tiny nonzero rows.
    peak = np.abs(x).max(axis=-1, keepdims=True)
    scaled = x / np.where(peak == 0, 1, peak)
    norm = np.linalg.norm(scaled, axis=-1, keepdims=True)
    return scaled / np.where(norm == 0, 1, norm), (peak * norm).ravel()


def _pearson(x, y):
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    a, _ = _unit(x - x.mean())
    b, _ = _unit(y - y.mean())
    return float(np.clip(a @ b, -1, 1))


def _loo_r2(x, y):
    """Leave one item out of a linear drift fit and compare to training-fold means."""
    n = len(x)
    if n < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    # Center and scale before using the linear model's deleted-residual identity.
    a, _ = _unit(x - x.mean())
    b, _ = _unit(y - y.mean())
    remaining = 1 - 1 / n - a**2
    if np.any(remaining <= 1e-12):
        # The omitted point supplies essentially all predictor variation.
        return None
    residual = (b - a * (a @ b)) / remaining
    return float(1 - (residual @ residual) * ((n - 1) / n) ** 2)


def _drift(x, y, delta):
    a, u = _unit(x)
    b, v = _unit(y)
    valid = (u > 0) & (v > 0)
    # Half squared chord equals 1 - cosine, even for very small angles.
    drift = np.minimum(2, 0.5 * np.sum((a[valid] - b[valid]) ** 2, axis=1))
    _, distance = _unit(y - x)
    return {
        "cosine_pairs": len(drift),
        "mean_cosine": float(1 - drift.mean()) if len(drift) else None,
        "mean_l2": float(distance.mean()),
        "cosine_distance_margin_delta_r": _pearson(drift, delta[valid]),
        "l2_margin_delta_r": _pearson(distance, delta),
        "cosine_distance_margin_delta_loo_r2": _loo_r2(drift, delta[valid]),
        "l2_margin_delta_loo_r2": _loo_r2(distance, delta),
    }


@validate_call
def representation_invariance(
    blocks: Blocks,
    item_ids: Names,
    clean: States,
    variant: States,
    clean_margins: Vector,
    variant_margins: Vector,
    transformation: Name,
) -> dict[str, object]:
    """Correlate per-block drift [blocks, items, features] with final semantic margin changes across matched items. Use one transformation per call."""
    x, y = _paired(blocks, item_ids, clean, variant)
    delta = _final_delta(item_ids, clean_margins, variant_margins)
    return _invariance(blocks, x, y, delta, transformation)


def _final_delta(item_ids, clean_margins, variant_margins):
    if len(clean_margins) != len(item_ids) or len(variant_margins) != len(item_ids):
        raise ValueError("Supply one final semantic margin per item and condition")
    return np.subtract(variant_margins, clean_margins)


def _invariance(blocks, x, y, delta, transformation):
    return {
        "transformation": transformation,
        "pairs": len(delta),
        "mean_final_margin_delta": float(delta.mean()),
        "layers": [
            {"block": block, **_drift(a, b, delta)} for block, a, b in zip(blocks, x, y)
        ],
        "interpretation": (
            "Equivalent prompts need not have identical states. Positive LOO R² "
            "means linear drift predictions beat training-fold means on held-out items. "
            "This requires at least four independent items and variation in each fit. "
            "Associations do not establish causality."
        ),
    }


def _targets(correct, clean_order, variant_order, size, count):
    if any(len(rows) != size for rows in (correct, clean_order, variant_order)):
        raise ValueError("Provide one target and two semantic mappings per item")
    indices = []
    for target, a, b in zip(correct, clean_order, variant_order):
        if (
            len(a) != count
            or len(b) != count
            or len(set(a)) != count
            or set(a) != set(b)
            or target not in a
        ):
            raise ValueError(
                "Each order must map head rows to the same distinct answers including the target"
            )
        indices.append((a.index(target), b.index(target)))
    return np.array(indices).T


def _margin(states, indices, head, normalization, epsilon, gain, offset, bias):
    h = states
    if normalization == "layernorm":
        h = h - h.mean(axis=1, keepdims=True)
    h = h / np.sqrt(np.mean(h * h, axis=1, keepdims=True) + epsilon)
    if gain is not None:
        h *= gain
    if offset is not None:
        h += offset
    scores = h @ head.T
    if bias is not None:
        scores += bias
    target = np.arange(len(indices)), indices
    correct = scores[target]
    scores[target] = -np.inf
    return correct - scores.max(axis=1)


@validate_call
def layerwise_semantic_margin(
    blocks: Blocks,
    item_ids: Names,
    clean: States,
    variant: States,
    head: Head,
    correct: Names,
    clean_order: Mappings,
    variant_order: Mappings,
    normalization: Normalization,
    epsilon: Epsilon = 1e-5,
    norm_weight: Vector | None = None,
    norm_bias: Vector | None = None,
    head_bias: Vector | None = None,
) -> dict[str, object]:
    """Apply the model's final normalization and candidate head to paired pre-normalization states [blocks, items, features]. Map head rows to semantic IDs per item and condition."""
    x, y = _paired(blocks, item_ids, clean, variant)
    width = x.shape[-1]
    if any(len(row) != width for row in head):
        raise ValueError("Head rows must match feature width")
    _check_affine(width, len(head), norm_weight, norm_bias, head_bias)
    indices = _targets(correct, clean_order, variant_order, len(item_ids), len(head))
    return _layerwise(
        blocks,
        x,
        y,
        indices,
        np.asarray(head),
        normalization,
        epsilon,
        norm_weight,
        norm_bias,
        head_bias,
    )


def _check_affine(width, count, norm_weight, norm_bias, head_bias):
    if any(v is not None and len(v) != width for v in (norm_weight, norm_bias)):
        raise ValueError(
            "Head rows and normalization parameters must match feature width"
        )
    if head_bias is not None and len(head_bias) != count:
        raise ValueError("Head bias must match the candidate count")


def _lead_counts(margins, prior):
    leading = margins > 0
    return {
        "leading": int(leading.sum()),
        "gained_since_previous": None
        if prior is None
        else int((leading & ~prior).sum()),
        "lost_since_previous": None if prior is None else int((~leading & prior).sum()),
    }


def _layerwise(
    blocks,
    x,
    y,
    indices,
    head,
    normalization,
    epsilon,
    norm_weight,
    norm_bias,
    head_bias,
):
    i, j = indices
    lens = head, normalization, epsilon, norm_weight, norm_bias, head_bias
    layers = []
    previous = None
    prior_clean = prior_variant = None
    for block, a, b in zip(blocks, x, y):
        base = _margin(a, i, *lens)
        changed = _margin(b, j, *lens)
        delta = changed - base
        gap = float(delta.mean())
        layers.append(
            {
                "block": block,
                "mean_clean_margin": float(base.mean()),
                "mean_variant_margin": float(changed.mean()),
                "mean_margin_delta": gap,
                "delta_change_since_previous": None
                if previous is None
                else gap - previous,
                "lost_lead": int(np.sum((base > 0) & (changed <= 0))),
                "gained_lead": int(np.sum((base <= 0) & (changed > 0))),
                "clean_leads": _lead_counts(base, prior_clean),
                "variant_leads": _lead_counts(changed, prior_variant),
                **_drift(a, b, delta),
            }
        )
        previous = gap
        prior_clean, prior_variant = base > 0, changed > 0
    return {
        "pairs": len(i),
        "normalization": normalization,
        "epsilon": epsilon,
        "layers": layers,
        "interpretation": (
            "Intermediate logit-lens margins are not calibrated predictions. "
            "Lead transitions compare each condition to its previous sampled block. "
            "A tie counts as no lead. Drift statistics use the current block's "
            "margin delta. Layer differences do not establish causality."
        ),
    }


def _tensor(captures, name):
    if captures is None:
        raise ValueError("Configure --captures to trace named tensors")
    tensor = captures.tensors.get(name)
    if not name.strip() or name in {".", ".."} or tensor is None:
        raise ValueError(f"Unknown capture tensor: {name}")
    if tensor.dtype not in {"F16", "BF16", "F32", "F64"}:
        raise ValueError("Expected F16, BF16, F32 or F64 captures")
    return tensor


def _state_width(captures, blocks, item_ids, clean, variant):
    shape = _tensor(captures, clean).shape
    if (
        len(shape) != 3
        or shape[:2] != (len(blocks), len(item_ids))
        or _tensor(captures, variant).shape != shape
    ):
        raise ValueError("Align both state tensors as [blocks, items, features]")
    _axes(blocks, item_ids, shape[-1])
    return shape[-1]


def _load(captures, **names):
    # Only called after all tensor headers, axes and label mappings pass preflight.
    # Checkpoint.region rechecks the shard path and file stamp on every read.
    arrays = {}
    provenance = {}
    for role, name in names.items():
        tensor = captures.tensors[name]
        raw = captures.region(name)
        values = raw.astype(np.float64, copy=False)
        if not np.isfinite(values).all() or values.min() < -1e30 or values.max() > 1e30:
            raise ValueError(f"{role} must be finite with magnitude at most 1e30")
        arrays[role] = values
        provenance[role] = {
            "name": name,
            "file": tensor.file,
            "shape": list(tensor.shape),
            "dtype": tensor.dtype,
            "sha256": hashlib.sha256(raw.view(np.uint8)).hexdigest(),
        }
    return arrays, {"capture_checkpoint": captures.identity, "provenance": provenance}


def register(server, captures, annotations):
    """Expose both tools even when no capture directory is configured."""

    @validate_call
    def capture_representation_invariance(
        blocks: Blocks,
        item_ids: Names,
        clean: CaptureName,
        variant: CaptureName,
        clean_margins: Vector,
        variant_margins: Vector,
        transformation: Name,
    ) -> dict[str, object]:
        """Compare two named --captures state tensors [blocks, items, features] against inline final semantic margins. Supply tensor names, not paths."""
        _state_width(captures, blocks, item_ids, clean, variant)
        delta = _final_delta(item_ids, clean_margins, variant_margins)
        arrays, source = _load(captures, clean=clean, variant=variant)
        return (
            _invariance(
                blocks, arrays["clean"], arrays["variant"], delta, transformation
            )
            | source
        )

    @validate_call
    def capture_layerwise_semantic_margin(
        blocks: Blocks,
        item_ids: Names,
        clean: CaptureName,
        variant: CaptureName,
        head: CaptureName,
        correct: Names,
        clean_order: Mappings,
        variant_order: Mappings,
        normalization: Normalization,
        epsilon: Epsilon = 1e-5,
        norm_weight: Vector | None = None,
        norm_bias: Vector | None = None,
        head_bias: Vector | None = None,
    ) -> dict[str, object]:
        """Trace named --captures residuals [blocks, items, features] using a named head [candidates, features]. Supply tensor names, semantic orders and inline affine parameters."""
        width = _state_width(captures, blocks, item_ids, clean, variant)
        shape = _tensor(captures, head).shape
        if len(shape) != 2 or not 2 <= shape[0] <= 32 or shape[1] != width:
            raise ValueError("Expected head shape [2 to 32 candidates, features]")
        _check_affine(width, shape[0], norm_weight, norm_bias, head_bias)
        indices = _targets(correct, clean_order, variant_order, len(item_ids), shape[0])
        arrays, source = _load(captures, clean=clean, variant=variant, head=head)
        return (
            _layerwise(
                blocks,
                arrays["clean"],
                arrays["variant"],
                indices,
                arrays["head"],
                normalization,
                epsilon,
                norm_weight,
                norm_bias,
                head_bias,
            )
            | source
        )

    server.add_tool(capture_representation_invariance, annotations=annotations)
    server.add_tool(capture_layerwise_semantic_margin, annotations=annotations)
