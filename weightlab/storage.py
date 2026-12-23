"""Byte-level analysis of bounded regions, independent of axis semantics."""

import hashlib
import math
from typing import Literal

import numpy as np
from pydantic import Field

from .experiments import Span, Spec


class Region(Spec):
    name: str = Field(min_length=1, max_length=1024)
    bounds: list[Span] | None = Field(None, max_length=32)
    source: Literal["base", "reference"] = "base"


class Selection:
    def __init__(self, checkpoint, region: Region):
        bounds = (
            None if region.bounds is None else [list(pair) for pair in region.bounds]
        )
        a = checkpoint.region(region.name, bounds)
        self.tensor = checkpoint.tensors[region.name]
        self.bounds = bounds if bounds is not None else [[0, n] for n in a.shape]
        self.values = a.reshape(-1)
        self.shape = a.shape
        self.bytes = self.values.view(np.uint8).reshape(a.size, a.itemsize)
        self.info = {
            "checkpoint": checkpoint.identity,
            "source": region.source,
            "name": region.name,
            "file": self.tensor.file,
            "stored_dtype": self.tensor.dtype,
            "bounds": self.bounds,
            "shape": list(a.shape),
            "elements": a.size,
            "nbytes": a.nbytes,
            "storage_sha256": hashlib.sha256(self.bytes.tobytes()).hexdigest(),
        }

    def point(self, i):
        indices = np.unravel_index(i, self.shape)
        coords = [lo + int(idx) for (lo, _), idx in zip(self.bounds, indices)]
        flat = 0
        for n, c in zip(self.tensor.shape, coords):
            flat = flat * n + c
        v = self.values[i]
        if self.values.dtype.kind in "iub":
            value = v.item()
            # JSON consumers often use binary64 for every number.
            if abs(value) > 2**53 - 1:
                value = str(value)
        else:
            value = float(v)
            if not math.isfinite(value):
                value = str(value)
        return {
            "coordinates": coords,
            "file_offset": self.tensor.offset + flat * self.values.itemsize,
            "value": value,
            "hex_bytes": self.bytes[i].tobytes().hex(),
        }

    def report(self, offset, count):
        if not 0 <= offset < self.values.size or not 1 <= count <= 64:
            raise ValueError(
                "Use an offset inside the selected region and a count from 1 to 64"
            )
        stop = min(offset + count, self.values.size)
        # Preserve exact integer order. Promote low-precision float formats for NumPy.
        x = self.values
        if x.dtype.kind not in "iub":
            x = x.astype(np.float64)
        finite = np.isfinite(x)
        valid = int(finite.sum())
        extrema = {}
        if valid:
            if valid == x.size:
                lo, hi = x.argmin(), x.argmax()
            else:
                lo = np.where(finite, x, np.inf).argmin()
                hi = np.where(finite, x, -np.inf).argmax()
            extrema = {"min": self.point(lo), "max": self.point(hi)}
        return {
            **self.info,
            "representation": "stored, unscaled",
            "finite": valid,
            "nan": int(np.isnan(x).sum()),
            "positive_inf": int(np.isposinf(x).sum()),
            "negative_inf": int(np.isneginf(x).sum()),
            "zeros": int((x == 0).sum()),
            "finite_extrema": extrema,
            "preview": [self.point(i) for i in range(offset, stop)],
            "next_offset": stop if stop < x.size else None,
        }


def compare_storage(left, right, limit):
    """Compare equal-shaped, equal-dtype regions bit for bit, including signed zero."""
    if left.shape != right.shape or left.tensor.dtype != right.tensor.dtype:
        raise ValueError(
            "Storage comparison requires matching shapes and stored dtypes"
        )
    difference = left.bytes != right.bytes
    changed = difference.any(axis=1)
    return {
        "left": left.info,
        "right": right.info,
        "changed_bytes": int(difference.sum()),
        "changed_elements": int(changed.sum()),
        "examples": [
            {"left": left.point(i), "right": right.point(i)}
            for i in np.flatnonzero(changed)[:limit]
        ],
    }
