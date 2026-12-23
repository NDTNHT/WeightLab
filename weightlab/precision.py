"""Explicit decoding and reproducible rounding for reversible weight edits."""

import hashlib
from typing import Annotated, Literal

import ml_dtypes
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

Precision = Literal[
    "fp64",
    "fp32",
    "fp16",
    "bf16",
    "fp8",
    "fp8_e4m3",
    "fp8_e5m2",
    "int4",
    "int8",
    "uint8",
    "int16",
    "int32",
]
FLOATS = {
    "fp64": np.float64,
    "fp32": np.float32,
    "fp16": np.float16,
    "bf16": ml_dtypes.bfloat16,
    "fp8_e4m3": ml_dtypes.float8_e4m3fn,
    "fp8_e5m2": ml_dtypes.float8_e5m2,
}
INTEGERS = {
    "int4": (-8, 7),
    "int8": (-128, 127),
    "uint8": (0, 255),
    "int16": (-32768, 32767),
    "int32": (-2147483648, 2147483647),
}
Positive = Annotated[float, Field(gt=0, strict=True, allow_inf_nan=False)]
Block = Annotated[int, Field(gt=0, le=2**31 - 1, strict=True)]


class Decode(BaseModel):
    """Affine input decoding. Scale can be a number or a named scale tensor."""

    model_config = ConfigDict(extra="forbid")
    scale: Positive | Annotated[str, Field(min_length=1, max_length=1024)]
    zero_point: Annotated[int, Field(strict=True)] = 0
    block_size: tuple[Block, Block] | None = None


def decode_matrix(cp, name, values, spec, expert=None, rows=None, cols=None):
    """Decode raw slices using absolute matrix coordinates, including partial blocks."""
    tensor = cp.tensors[name]
    if tensor.dtype not in (
        "I8",
        "U8",
        "I16",
        "U16",
        "I32",
        "U32",
        "F8_E4M3",
        "F8_E5M2",
    ):
        raise ValueError(
            "Explicit decoding requires 8/16/32-bit integer or FP8 storage"
        )
    if values.dtype.kind in "iu":
        info = np.iinfo(values.dtype)
        if not int(info.min) <= spec.zero_point <= int(info.max):
            raise ValueError("zero_point outside stored integer range")
    elif spec.zero_point:
        raise ValueError("FP8 requires zero_point=0")
    scale = spec.scale
    if isinstance(scale, str):
        aux = cp.tensors.get(scale)
        if aux is None or aux.dtype not in ("F64", "F32", "F16", "BF16", "F8_E8M0"):
            raise ValueError("Expected a named floating scale tensor")
        if spec.block_size is None:
            if aux.shape not in ((), (1,), (1, 1)):
                raise ValueError("Non-scalar scale requires block_size")
            scale = float(cp.region(scale).item())
        else:
            if values.ndim != 2:
                raise ValueError("Block decoding requires a matrix")
            h, w = tensor.shape[-2:]
            bh, bw = spec.block_size
            grid = ((h + bh - 1) // bh, (w + bw - 1) // bw)
            prefix = tensor.shape[:-2]
            squeezed = grid[1] == 1 and aux.shape == prefix + grid[:1]
            if not squeezed and aux.shape != prefix + grid:
                raise ValueError(
                    "Scale shape must match the full block grid including experts"
                )
            r, c = (rows or (0, h))[0], (cols or (0, w))[0]
            i = (np.arange(values.shape[0]) + r) // bh
            j = (np.arange(values.shape[1]) + c) // bw
            bounds = [] if expert is None else [[expert, expert + 1]]
            bounds.append([int(i[0]), int(i[-1]) + 1])
            if not squeezed:
                bounds.append([int(j[0]), int(j[-1]) + 1])
            blocks = (
                cp.region(scale, bounds)
                .astype(float)
                .reshape(int(i[-1] - i[0] + 1), -1)
            )
            scale = blocks[np.ix_(i - i[0], j - j[0])]
    elif spec.block_size is not None:
        raise ValueError("block_size requires a named scale tensor")
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Scales must be finite and positive")
    with np.errstate(over="ignore"):
        result = (values.astype(float) - spec.zero_point) * scale
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite decoded values")
    return result


def round_edit(original, candidate, precision, scale=None, zero_point=0):
    """Round changed coordinates only. Return decoded values and encoding metadata."""
    precision = "fp8_e4m3" if precision == "fp8" else precision
    mask = candidate != original
    x = candidate[mask]
    integer = precision in INTEGERS
    if not integer and precision not in FLOATS:
        raise ValueError("Unknown precision")
    if integer:
        low, high = INTEGERS[precision]
        if type(zero_point) is not int or not low <= zero_point <= high:
            raise ValueError("Invalid output zero_point")
    elif zero_point:
        raise ValueError("Only integer formats accept a zero point")
    if integer or precision.startswith("fp8"):
        if scale is None:
            if integer:
                pos = float(x.max(initial=0))
                neg = -float(x.min(initial=0))
                if (pos and high == zero_point) or (neg and low == zero_point):
                    raise ValueError("Choose a zero point that covers the edited signs")
                scale = (
                    max(pos / max(1, high - zero_point), neg / max(1, zero_point - low))
                    or 1.0
                )
            else:
                scale = (
                    float(np.abs(x).max(initial=0))
                    / float(ml_dtypes.finfo(FLOATS[precision]).max)
                    or 1.0
                )
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Expected a positive finite output scale")
    elif scale is not None:
        raise ValueError("Only FP8 and integer outputs use scale")
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = x / (scale if scale is not None else 1.0)
        if integer:
            codes = np.rint(scaled) + zero_point
            if np.any((codes < low) | (codes > high)):
                raise ValueError("Integer overflow. Increase scale or change precision")
            codes = codes.astype(np.int8 if precision == "int4" else precision)
        else:
            codes = scaled.astype(FLOATS[precision])
        decoded = (codes.astype(float) - zero_point) * (
            scale if scale is not None else 1.0
        )
    if not np.isfinite(decoded).all():
        raise ValueError("Floating point overflow. Increase scale or change precision")
    y = original.astype(float, copy=True)
    y[mask] = decoded
    return y, {
        "precision": precision,
        "scale": scale,
        "zero_point": zero_point,
        "rounded_elements": int(mask.sum()),
        "rounded_back": int(np.count_nonzero(decoded == original[mask])),
        "max_rounding_error": float(np.abs(decoded - x).max(initial=0)),
        "code_sha256": hashlib.sha256(codes.tobytes()).hexdigest(),
    }
