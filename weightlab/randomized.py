"""Seeded randomized range finding for whole, unpatched checkpoint matrices."""

import math

import numpy as np

from .mathops import _GAP_WARNING, _finite, cutoff_diagnostic

# A full product is never materialized. Cap both the matrix tile and the
# combined tall and wide sketches, including space for temporary QR copies.
_TILE = 1024
_MAX_SKETCH_ELEMENTS = 4_000_000


def _product(
    checkpoint, name, expert, shape, basis, *, transpose, measure=False, decode=None
):
    rows, cols = shape
    result = np.zeros((cols if transpose else rows, basis.shape[1]))
    norm = 0.0
    for i in range(0, rows, _TILE):
        end_i = min(i + _TILE, rows)
        for j in range(0, cols, _TILE):
            end_j = min(j + _TILE, cols)
            tile = checkpoint.read(
                name,
                **({"decode": decode} if decode else {}),
                expert=expert,
                rows=[i, end_i],
                cols=[j, end_j],
            )
            tile = _finite(np.asarray(tile, dtype=np.float64))
            if measure:
                scale = float(np.max(np.abs(tile)))
                if scale:
                    norm = math.hypot(norm, scale * float(np.linalg.norm(tile / scale)))
            if transpose:
                result[j:end_j] += tile.T @ basis[i:end_i]
            else:
                result[i:end_i] += tile @ basis[j:end_j]
    return result, norm


def randomized_spectrum(
    checkpoint,
    name: str,
    expert: int | None = None,
    k: int = 10,
    seed: int = 0,
    oversampling: int = 8,
    iterations: int = 2,
    decode=None,
):
    """Estimate leading values with a Gaussian range finder and stabilized power steps."""
    for label, value, lo, hi in (
        ("k", k, 1, 64),
        ("seed", seed, 0, 2**32 - 1),
        ("oversampling", oversampling, 0, 64),
        ("iterations", iterations, 0, 5),
    ):
        if type(value) is not int or not lo <= value <= hi:
            raise ValueError(f"{label} must be an integer in [{lo}, {hi}]")
    tensor = checkpoint.tensors.get(name)
    if tensor is None:
        raise ValueError(f"Unknown tensor: {name}")
    shape = tensor.shape
    if len(shape) == 3:
        if type(expert) is not int or not 0 <= expert < shape[0]:
            raise ValueError("Select a valid expert on axis 0")
        shape = shape[1:]
    elif len(shape) != 2 or expert is not None:
        raise ValueError("Select a matrix or one expert from a rank-three stack")
    if not min(shape):
        raise ValueError("Expected a nonempty matrix")
    k = min(k, min(shape))
    width = min(k + oversampling, min(shape))
    if sum(shape) * width > _MAX_SKETCH_ELEMENTS:
        raise ValueError("Sketch exceeds 4,000,000 entries. Reduce k or oversampling.")

    def multiply(basis, transpose=False, measure=False):
        return _product(
            checkpoint,
            name,
            expert,
            shape,
            basis,
            transpose=transpose,
            measure=measure,
            decode=decode,
        )

    rng = np.random.Generator(np.random.PCG64(seed))
    sketch, norm = multiply(rng.standard_normal((shape[1], width)), measure=True)
    passes = 1
    if norm:
        for _ in range(iterations):
            dual, _ = multiply(np.linalg.qr(sketch, mode="reduced")[0], transpose=True)
            sketch, _ = multiply(np.linalg.qr(dual, mode="reduced")[0])
            passes += 2
        projected, _ = multiply(np.linalg.qr(sketch, mode="reduced")[0], transpose=True)
        passes += 1
        s = np.linalg.svd(projected, compute_uv=False)
        if not np.isfinite(s).all():
            raise ValueError("Nonfinite projected singular values")
        captured = min(1.0, float(np.sum((s[:k] / norm) ** 2)))
    else:
        s = np.zeros(width)
        captured = None
    cutoff = cutoff_diagnostic(s, k, full_dimension=min(shape))
    warnings = [
        (
            "Projected spectrum only. Leading values can be underestimated and gaps "
            "can be distorted. Increase oversampling or power iterations and compare seeds."
        )
    ]
    if cutoff["near_tie"]:
        warnings.append(_GAP_WARNING)
    if cutoff["status"] == "next_value_unavailable":
        warnings.append("Increase oversampling to estimate the cutoff gap.")
    return {
        "checkpoint": checkpoint.identity,
        "name": name,
        "expert": expert,
        "shape": list(shape),
        "stored_dtype": tensor.dtype,
        "decoded_dtype": "float64" if decode or tensor.dtype == "F64" else "float32",
        "decode": decode.model_dump(mode="json") if decode else None,
        "computation_dtype": "float64",
        "method": "randomized_svd",
        "approximate": True,
        "seed": seed,
        "k": k,
        "oversampling": oversampling,
        "sketch_width": width,
        "iterations": iterations,
        "matrix_passes": passes,
        "singular_values": s[:k].tolist(),
        "frobenius_norm": norm,
        "captured_energy_fraction": captured,
        "residual_energy_fraction": None if captured is None else 1 - captured,
        "cutoff": cutoff,
        "warnings": warnings,
    }
