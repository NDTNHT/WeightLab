"""Bounded decoded comparisons. The base is the candidate in every report."""

import heapq
import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .streaming import iter_tiles

_LAYER = re.compile(r"(?:^|\.)(?:layers|blocks|block|h)\.(\d+)(?:\.|$)")
_ALIGNMENT = (
    "Coordinate comparison only. Verify model lineage, token IDs, axes, expert "
    "order and neuron order externally before interpreting differences."
)


def _integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{label} must be an integer in [{low}, {high}]")


def _checked(values):
    x = np.asarray(values, dtype=np.float64)
    if not x.size:
        raise ValueError("empty selection")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite values in decoded selection")
    if np.max(np.abs(x)) > 1e120:
        raise ValueError("magnitude exceeds supported range for squared errors")
    return x


def _metrics(count, error_sq, reference_sq, maximum):
    relative = math.sqrt(error_sq) / math.sqrt(reference_sq) if reference_sq else None
    return {
        "elements": count,
        "error_sum_squares": error_sq,
        "reference_sum_squares": reference_sq,
        "rmse": math.sqrt(error_sq / count),
        "max_abs_error": maximum,
        "relative_error": relative
        if relative is None or math.isfinite(relative)
        else None,
    }


@dataclass
class _Totals:
    count: int = 0
    error_sq: float = 0.0
    reference_sq: float = 0.0
    maximum: float = 0.0

    def add(self, other):
        self.count += other.count
        self.error_sq += other.error_sq
        self.reference_sq += other.reference_sq
        self.maximum = max(self.maximum, other.maximum)

    def report(self):
        return _metrics(self.count, self.error_sq, self.reference_sq, self.maximum)


def _read(cp, name, bounds, decode=None):
    if len(bounds) > 3:
        # Unscaled floating arrays of arbitrary rank have no expert semantics.
        dtype = cp.tensors[name].dtype
        if dtype not in ("BF16", "F16", "F32", "F64", "F8_E8M0"):
            raise ValueError("unsupported decoded tensor above rank three")
        return cp.region(name, bounds)
    expert = None
    if len(bounds) == 3:
        (start, stop), *bounds = bounds
        if stop != start + 1:
            raise ValueError("expected one axis-zero slice per tile")
        expert = start
    return cp.read(
        name,
        expert=expert,
        **({"decode": decode} if decode else {}),
        rows=bounds[0] if bounds else None,
        cols=bounds[1] if len(bounds) == 2 else None,
    )


def _pair_totals(base, reference, name):
    total = _Totals()
    for bounds, values in iter_tiles(base, name):
        x = _checked(values).reshape(-1)
        y = _checked(_read(reference, name, bounds)).reshape(-1)
        if x.shape != y.shape:
            raise ValueError("tile shapes differ")
        diff = x - y
        total.add(
            _Totals(
                x.size,
                float(np.sum(diff**2)),
                float(np.sum(y**2)),
                float(np.max(np.abs(diff))),
            )
        )
    if not total.count:
        raise ValueError("empty tensor")
    if total.count != math.prod(base.tensors[name].shape):
        raise ValueError("incomplete tensor scan")
    return total


def _layer(name):
    match = _LAYER.search(name)
    return name[: match.end(1)] if match else None


def compare_layers(
    base,
    reference,
    query: str = "",
    offset: int = 0,
    limit: int = 25,
    *,
    by_layer: bool = False,
):
    """Page the sorted union of matching tensor names. Pool only complete pairs."""
    if reference is None:
        raise ValueError("configure --reference to compare checkpoints")
    _integer(limit, 1, 100, "limit")
    _integer(offset, 0, 2**63 - 1, "offset")
    needle = query.casefold()
    names = sorted(
        n
        for n in base.tensors.keys() | reference.tensors.keys()
        if needle in n.casefold()
    )
    page = names[offset : offset + limit]
    total = len(names)
    if by_layer:
        groups = {}
        for name in names:
            groups.setdefault(_layer(name), []).append(name)
        total = len(groups)
        page = [
            n for group in list(groups)[offset : offset + limit] for n in groups[group]
        ]
    items, pooled = [], {}
    counts = Counter()
    statuses = Counter()
    group_counts = {}
    ranked = []
    for name in page:
        a, b = base.tensors.get(name), reference.tensors.get(name)
        layer = _layer(name)
        item = {
            "name": name,
            "layer": layer,
            "base_dtype": a.dtype if a else None,
            "reference_dtype": b.dtype if b else None,
            "base_shape": list(a.shape) if a else None,
            "reference_shape": list(b.shape) if b else None,
        }
        if a is None or b is None:
            item["status"] = "missing_base" if a is None else "missing_reference"
        elif a.shape != b.shape:
            item["status"] = "shape_mismatch"
        elif any(t.dtype.startswith(("I", "U", "BOOL")) for t in (a, b)):
            item["status"] = "raw_only"
        else:
            try:
                totals = _pair_totals(base, reference, name)
            except (ValueError, TypeError) as exc:
                if "Checkpoint changed" in str(exc):
                    raise
                item.update(status="unavailable", reason=str(exc))
            else:
                item.update(status="compared", **totals.report())
                pooled.setdefault(layer, _Totals()).add(totals)
                counts[layer] += 1
                ranked.append(item)
                ranked.sort(key=lambda row: -row["rmse"])
                del ranked[5:]
        statuses[item["status"]] += 1
        group_counts.setdefault(layer, Counter())[item["status"]] += 1
        if not by_layer or (item["status"] != "compared" and len(items) < 10):
            items.append(item)
    end = offset + (len(group_counts) if by_layer else len(items))
    layers = [
        {
            "layer": layer,
            "tensors": counts[layer],
            "status_counts": dict(summary),
            **(
                pooled[layer].report()
                if layer in pooled
                else {"elements": 0, "rmse": None}
            ),
        }
        for layer, summary in group_counts.items()
        if by_layer or layer in pooled
    ]
    layers.sort(key=lambda row: (row["rmse"] is None, -(row["rmse"] or 0)))
    return {
        "base": base.identity,
        "reference": reference.identity,
        "representation": "decoded, float64 accumulation",
        "alignment": _ALIGNMENT,
        "scope": "Page only. Includes matched auxiliary tensors. Verify alignment before interpreting high RMSE.",
        "page_unit": "layers" if by_layer else "tensors",
        "item_scope": "first 10 exclusions" if by_layer else "all page entries",
        "tensors_scanned": len(page),
        "query": query,
        "total": total,
        "offset": offset,
        "next_offset": end if end < total else None,
        "status_counts": dict(statuses),
        "items": items,
        "layers": layers,
        "largest_rmse": [{"name": i["name"], "rmse": i["rmse"]} for i in ranked[:5]],
    }


def _blocks(x, rows, cols, operation):
    return operation.reduceat(operation.reduceat(x, rows, axis=0), cols, axis=1)


def quantization_error(
    base,
    reference,
    name: str,
    reference_name: str | None = None,
    expert: int | None = None,
    block_size: list[int] | None = None,
    top: int = 10,
    decode=None,
    reference_decode=None,
):
    """Rank non-overlapping decoded blocks by RMSE, including partial edges."""
    if reference is None:
        raise ValueError("configure --reference for quantization analysis")
    _integer(top, 1, 64, "top")
    other = name if reference_name is None else reference_name
    a, b = base.tensors.get(name), reference.tensors.get(other)
    if a is None or b is None:
        raise ValueError("unknown candidate or reference tensor")
    if a.shape != b.shape or len(a.shape) not in (2, 3) or min(a.shape) <= 0:
        raise ValueError("require matching nonempty rank-two or rank-three shapes")
    if len(a.shape) == 3:
        _integer(expert, 0, a.shape[0] - 1, "expert")
    elif expert is not None:
        raise ValueError("expert requires a rank-three stack")
    grid = base.block if block_size is None else block_size
    if not isinstance(grid, list) or len(grid) != 2:
        raise ValueError(
            "supply block_size [rows, columns] or configure weight_block_size"
        )
    for value in grid:
        _integer(value, 1, 4_000_000, "block_size dimension")
    h, w = grid
    n, m = a.shape[-2:]
    area = min(h, n) * min(w, m)
    if area > 4_000_000:
        raise ValueError("each block must fit within 4,000,000 elements")
    # Group whole blocks into rectangular reads. Keep tiny blocks vectorized.
    budget = max(1, 262144 // area)
    across = min((m + w - 1) // w, budget)
    tile_width = across * w
    tile_height = (budget // across) * h
    prefix = [] if expert is None else [[expert, expert + 1]]
    total, worst = _Totals(), []
    block_count = 0
    for i in range(0, n, tile_height):
        for j in range(0, m, tile_width):
            bounds = prefix + [
                [i, min(i + tile_height, n)],
                [j, min(j + tile_width, m)],
            ]
            x = _checked(_read(base, name, bounds, decode))
            y = _checked(_read(reference, other, bounds, reference_decode))
            delta = np.abs(x - y)
            rows = np.arange(0, x.shape[0], h)
            cols = np.arange(0, x.shape[1], w)
            sizes = np.outer(
                np.minimum(h, x.shape[0] - rows), np.minimum(w, x.shape[1] - cols)
            )
            error = _blocks(delta**2, rows, cols, np.add)
            energy = _blocks(y**2, rows, cols, np.add)
            peaks = _blocks(delta, rows, cols, np.maximum)
            total.add(
                _Totals(
                    x.size, float(error.sum()), float(energy.sum()), float(peaks.max())
                )
            )
            block_count += error.size
            mse = error / sizes
            for index in np.argsort(-mse.ravel(), kind="stable")[:top]:
                r, c = np.unravel_index(index, error.shape)
                row, col = i + int(rows[r]), j + int(cols[c])
                info = _metrics(
                    int(sizes[r, c]),
                    float(error[r, c]),
                    float(energy[r, c]),
                    float(peaks[r, c]),
                )
                info["block"] = [row // h, col // w]
                info["bounds"] = prefix + [
                    [row, min(row + h, n)],
                    [col, min(col + w, m)],
                ]
                entry = (info["rmse"], -row, -col, info)
                if len(worst) < top:
                    heapq.heappush(worst, entry)
                else:
                    heapq.heappushpop(worst, entry)
    return {
        "base": base.identity,
        "reference": reference.identity,
        "name": name,
        "reference_name": other,
        "expert": expert,
        "shape": list(a.shape),
        "base_dtype": a.dtype,
        "decode": decode.model_dump(mode="json") if decode else None,
        "reference_decode": reference_decode.model_dump(mode="json")
        if reference_decode
        else None,
        "reference_dtype": b.dtype,
        "representation": "decoded, float64 accumulation",
        "block_size": grid,
        "configured_block_size": base.block,
        "blocks": block_count,
        "global": total.report(),
        "worst_blocks": [entry[-1] for entry in sorted(worst, reverse=True)],
        "alignment": _ALIGNMENT,
        "scope": "Errors are attributable to quantization only for an aligned pre-quantization reference with no other changes. Analysis blocks do not override decoding scales.",
    }


def _axis_matches(a, b):
    size = a.shape[0]
    if size < 2:
        return {"status": "singleton"}
    if size > 65536:
        return {"status": "axis exceeds 65536 coordinates"}
    # Compare a deterministic subset of vectors against all coordinates. Reject
    # near-ties (duplicates) and weak improvements over the original position.
    sample = np.linspace(0, size - 1, min(32, size), dtype=int)
    an = np.linalg.norm(a[sample], axis=1)
    bn = np.linalg.norm(b, axis=1)
    dots = a[sample] @ b.T
    denominator = an[:, None] * bn[None, :]
    valid = denominator > 0
    np.divide(dots, denominator, out=dots, where=valid)
    dots[~valid] = -np.inf
    matches = []
    for coord, scores in zip(sample, dots):
        best = int(scores.argmax())
        value = scores[best]
        if best == coord or value < 0.99 or not np.isfinite(scores[coord]):
            continue
        second = np.partition(scores, -2)[-2]
        if value - second >= 0.01 and value - scores[coord] >= 0.05:
            matches.append(
                {
                    "reference_index": int(coord),
                    "candidate_index": best,
                    "cosine": float(min(value, 1.0)),
                }
            )
    return {
        "status": "checked",
        "sampled": len(sample),
        "possible_permutation": len({m["candidate_index"] for m in matches}) >= 2,
        "strong_off_axis_matches": len(matches),
        "examples": matches[:5],
    }


def alignment_diagnostics(a, b):
    """Look for strong off-diagonal cosine matches on each axis separately."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim != 2 or a.size > 4_194_304:
        raise ValueError("require matching matrices with at most 4,194,304 entries")
    a, b = _checked(a), _checked(b)
    rows, cols = _axis_matches(a, b), _axis_matches(a.T, b.T)
    return {
        "rows": rows,
        "columns": cols,
        "possible_permutation": any(
            d.get("possible_permutation") for d in (rows, cols)
        ),
        "method": "Up to 32 evenly spaced vectors per axis. At least two distinct off-axis matches with cosine >=0.99, runner-up gap >=0.01 and same-position improvement >=0.05.",
        "scope": _ALIGNMENT
        + " Sampling, ties, zero vectors and simultaneous axis permutations can hide mismatches.",
    }
