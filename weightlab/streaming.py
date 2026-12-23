"""Bounded row-major scans, full-population moments and sampled quantiles."""

import hashlib
import math

import numpy as np

from .checkpoint import MAX_ELEMENTS

_CHUNK = 262_144
_SAMPLE = 65_536


def _tensor(checkpoint, name):
    if name not in checkpoint.tensors:
        raise ValueError(f"Unknown tensor: {name}")
    tensor = checkpoint.tensors[name]
    if not math.prod(tensor.shape):
        raise ValueError("Cannot summarize an empty tensor")
    return tensor


def iter_tiles(checkpoint, name, *, raw=False, chunk_elements=_CHUNK, decode=None):
    """Yield contiguous (half-open bounds, values) tiles with all axes intact.

    A rank-three tensor is scanned one plane at a time, without assigning any
    semantic meaning to its first axis. No list of tiles is materialized.
    """
    if type(chunk_elements) is not int or not 1 <= chunk_elements <= MAX_ELEMENTS:
        raise ValueError(f"chunk_elements must be in 1..{MAX_ELEMENTS}")
    tensor = _tensor(checkpoint, name)
    shape = tensor.shape
    rank = len(shape)
    if decode and (rank > 3 or raw):
        raise ValueError("Explicit decoding requires rank <= 3 and raw=False")
    if not raw:
        if not decode and tensor.dtype.startswith(("I", "U", "BOOL")):
            raise ValueError("Integer/boolean storage requires raw=True")
        if rank > 3 and tensor.dtype in {"F8_E4M3", "F8_E5M2"}:
            raise ValueError("Higher-rank FP8 decoding is unsupported. Use raw=True.")

    # Fill the innermost axes first so concatenating flattened tiles exactly
    # reproduces storage order, including partial rows and the final tile.
    step = [1] * rank
    remaining = chunk_elements
    for axis in reversed(range(rank)):
        if rank == 3 and axis == 0:
            break
        step[axis] = min(shape[axis], remaining)
        if step[axis] < shape[axis]:
            break
        remaining //= step[axis]

    start = [0] * rank
    while True:
        bounds = [[i, min(i + size, n)] for i, size, n in zip(start, step, shape)]
        if raw or rank > 3:
            a = checkpoint.region(name, bounds)
            if not raw:
                dtype = np.float64 if tensor.dtype == "F64" else np.float32
                a = a.astype(dtype, copy=False)
        else:
            a = checkpoint.read(
                name,
                **({"decode": decode} if decode else {}),
                expert=start[0] if rank == 3 else None,
                rows=bounds[0] if rank == 1 else bounds[-2] if rank else None,
                cols=bounds[-1] if rank >= 2 else None,
            )
            if rank == 3:
                a = a[None, :, :]
        yield bounds, a
        for axis in reversed(range(rank)):
            start[axis] += step[axis]
            if start[axis] < shape[axis]:
                break
            start[axis] = 0
        else:
            return


def _json_number(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, int) and abs(value) > 2**53 - 1:
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class _Moments:
    """Parallel variance merge in units of the largest magnitude seen so far."""

    def __init__(self):
        self.n = 0
        self.scale = self.mean = self.m2 = self.l1 = self.squares = 0.0

    def add(self, values):
        x = values.astype(np.float64, copy=False)
        scale = max(self.scale, float(np.abs(x).max()))
        total = self.n + x.size
        if scale:
            if scale > self.scale:
                ratio = self.scale / scale
                self.mean *= ratio
                self.l1 *= ratio
                self.m2 *= ratio**2
                self.squares *= ratio**2
                self.scale = scale
            x = x / scale
            mean = float(x.mean())
            delta = mean - self.mean
            self.m2 += (
                float(np.sum((x - mean) ** 2)) + delta**2 * self.n * x.size / total
            )
            self.mean += delta * (x.size / total)
            self.l1 += float(np.abs(x).sum())
            self.squares += float(np.sum(x**2))
        self.n = total

    def report(self):
        metrics = {
            "mean": self.mean,
            "std": math.sqrt(self.m2 / max(1, self.n)),
            "l1_norm": self.l1,
            "frobenius_norm": math.sqrt(self.squares),
            "rms": math.sqrt(self.squares / max(1, self.n)),
        }
        return {
            key: _json_number(self.scale * value) if self.n else None
            for key, value in metrics.items()
        }


def _edges(lo, hi, bins, dtype):
    if dtype.kind in "iub":
        # Integer boundaries remain exact, even for adjacent uint64 values.
        first, width = int(lo), int(hi) - int(lo) + 1
        bins = min(bins, width)
        return [first + i * width // bins for i in range(bins + 1)]
    if lo == hi:
        return [lo, hi]
    t = np.linspace(0.0, 1.0, bins + 1)
    if lo < 0 < hi:
        edges = (1.0 - t) * lo + t * hi
    else:
        edges = lo + t * (hi - lo)
    edges[0], edges[-1] = lo, hi
    return np.unique(edges).tolist()


def _scan(checkpoint, name, raw, digest, decode):
    for _, a in iter_tiles(checkpoint, name, raw=raw, decode=decode):
        x = a.reshape(-1)
        digest.update(x.view(np.uint8))
        # Promote low-precision types before comparisons. Keep exact integers
        # for extrema, histogram boundaries and observed order statistics.
        yield x if x.dtype.kind in "iub" else x.astype(np.float64, copy=False)


def tensor_statistics(
    checkpoint,
    name: str,
    *,
    bins: int = 32,
    percentiles: list[float] | None = None,
    raw: bool = False,
    decode=None,
):
    """Summarize a complete tensor in two bounded passes over finite values.

    Histograms cover the entire finite population. Percentiles use empirical
    inverse CDFs, either exact or from a reproducible uniform sample. The DKW
    error bound describes CDF probability, not absolute weight error.
    """
    if type(bins) is not int or not 1 <= bins <= 256:
        raise ValueError("bins must be in 1..256")
    levels = [0, 1, 5, 25, 50, 75, 95, 99, 100] if percentiles is None else percentiles
    if len(levels) > 64 or any(
        type(p) not in (int, float) or not 0 <= p <= 100 for p in levels
    ):
        raise ValueError("Use up to 64 percentile levels in [0, 100]")
    tensor = _tensor(checkpoint, name)
    size = math.prod(tensor.shape)
    moments = _Moments()
    zeros = nan = pos_inf = neg_inf = offset = 0
    lo = hi = lo_index = hi_index = None
    first = hashlib.sha256()
    for x in _scan(checkpoint, name, raw, first, decode):
        mask = np.isfinite(x)
        valid = x if mask.all() else x[mask]
        if valid.size != x.size:
            nan += int(np.isnan(x).sum())
            pos_inf += int(np.isposinf(x).sum())
            neg_inf += int(np.isneginf(x).sum())
        if valid.size:
            zeros += int((valid == 0).sum())
            moments.add(valid)
            low, high = valid.min().item(), valid.max().item()
            if lo is None or low < lo:
                lo, lo_index = low, offset + int((x == low).argmax())
            if hi is None or high > hi:
                hi, hi_index = high, offset + int((x == high).argmax())
        offset += x.size
    n = moments.n
    if offset != size:
        raise ValueError("Incomplete tensor scan")
    result = {
        "checkpoint": checkpoint.identity,
        "name": name,
        "file": tensor.file,
        "shape": list(tensor.shape),
        "stored_dtype": tensor.dtype,
        "representation": "stored, unscaled" if raw else "decoded",
        "value_dtype": tensor.dtype
        if raw
        else ("float64" if decode or tensor.dtype == "F64" else "float32"),
        "decode": decode.model_dump(mode="json") if decode else None,
        "values_sha256": first.hexdigest(),
        "elements": size,
        "finite": n,
        "nonfinite": size - n,
        "nan": nan,
        "positive_inf": pos_inf,
        "negative_inf": neg_inf,
        "zeros": zeros,
        "zero_fraction": zeros / n if n else None,
        "min": _json_number(lo),
        "max": _json_number(hi),
        "min_index": [int(i) for i in np.unravel_index(lo_index, tensor.shape)]
        if n
        else None,
        "max_index": [int(i) for i in np.unravel_index(hi_index, tensor.shape)]
        if n
        else None,
        "scope": "Finite values only. Population moments in float64. Overflowing norms are null.",
        **moments.report(),
        "histogram": None,
        "percentiles": [],
        "sampling": None,
    }
    if not n:
        return result

    edges = _edges(lo, hi, bins, x.dtype)
    cuts = np.array(edges[1:-1], dtype=x.dtype)
    counts = np.zeros(len(edges) - 1, dtype=np.int64)
    # Drawing positions after the finite count is known avoids allocating
    # priorities or an index vector proportional to the tensor size.
    sample_size = min(_SAMPLE, n) if any(0 < p < 100 for p in levels) else 0
    approximate = 0 < sample_size < n
    sample = np.empty(sample_size, dtype=x.dtype)
    positions = (
        np.sort(np.random.Generator(np.random.PCG64(0)).integers(n, size=sample_size))
        if approximate
        else np.arange(sample_size)
    )
    second = hashlib.sha256()
    seen = cursor = 0
    # Recenter narrow ranges before conversion or normalization. Adjacent
    # uint64 values can become identical in float64, and a large shared
    # offset can consume the significant digits needed for a small variance.
    recenter = (
        x.dtype.kind != "b"
        and lo < hi
        and (lo >= 0 or hi <= 0)
        and hi - lo < 0.01 * max(abs(lo), abs(hi))
    )
    centered = _Moments()
    for x in _scan(checkpoint, name, raw, second, decode):
        values = x[np.isfinite(x)]
        if recenter and values.size:
            centered.add(values - lo)
        ids = np.searchsorted(cuts, values, side="right")
        counts += np.bincount(ids, minlength=counts.size)
        end = seen + values.size
        stop = int(np.searchsorted(positions, end))
        sample[cursor:stop] = values[positions[cursor:stop] - seen]
        cursor, seen = stop, end
    if first.digest() != second.digest() or seen != n:
        raise ValueError("Tensor values changed between passes. Reopen before reading.")
    if recenter:
        result["std"] = centered.report()["std"]
    sample.sort()
    result["histogram"] = {
        "edges": [_json_number(edge) for edge in edges],
        "counts": counts.tolist(),
        "intervals": "[left,right)"
        if x.dtype.kind in "iub"
        else "[left,right), final bin closed",
        "requested_bins": bins,
    }
    result["sampling"] = {
        "method": "uniform with replacement" if approximate else "exact",
        "seed": 0 if approximate else None,
        "generator": "PCG64" if approximate else None,
        "sample_size": sample_size,
        "population": n,
        "cdf_error_bound_95": math.sqrt(math.log(40) / (2 * sample_size))
        if approximate
        else 0.0,
        "quantile_method": "inverted_cdf, endpoints from exact extrema",
    }
    for p in levels:
        if p == 0 or p == 100:
            value = lo if p == 0 else hi
        else:
            value = sample[max(0, math.ceil(p * sample_size / 100) - 1)]
        result["percentiles"].append({"p": p, "value": _json_number(value)})
    return result
