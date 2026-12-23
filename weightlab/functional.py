"""Replay routed SwiGLU mixtures on embeddings or named SafeTensors inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .checkpoint import Checkpoint
from .expert_scan import EMBED, PREFIX, layout


def capture_router_inputs(modules, forward, *, rows):
    """Observe one eval forward; rows index flattened [batch, time] in item order.

    Pass the actual router projection modules, not their surrounding blocks.
    The returned CPU arrays can be saved directly with safetensors.numpy.
    """
    from contextlib import ExitStack

    import torch

    if not (
        1 <= len(modules) <= 8
        and all(type(i) is int and i >= 0 for i in modules)
        and len({id(m) for m in modules.values()}) == len(modules)
        and all(not m.training for m in modules.values())
        and 1 <= len(rows) <= 256
        and all(type(i) is int and i >= 0 for i in rows)
        and len(set(rows)) == len(rows)
    ):
        raise ValueError("Expected distinct eval routers and unique nonnegative rows")
    result = {}

    def observer(layer):
        name = f"router_input.{layer}"

        def hook(_module, args):
            if name in result or not args:
                raise ValueError("Expected one positional input call per router")
            x = args[0]
            if not (
                isinstance(x, torch.Tensor)
                and x.is_floating_point()
                and x.ndim in (2, 3)
                and 1 <= x.shape[-1] <= 8192
                and max(rows) < x.numel() // x.shape[-1]
            ):
                raise ValueError("Expected valid router rows in [N,H] or [B,T,H]")
            # Advanced indexing copies only selected rows, even on noncontiguous inputs.
            idx = torch.tensor(rows, device=x.device)
            selected = x[idx] if x.ndim == 2 else x[idx // x.size(1), idx % x.size(1)]
            result[name] = _checked(selected.detach().double().cpu().numpy())

        return hook

    with ExitStack() as stack, torch.inference_mode():
        for layer, module in modules.items():
            handle = module.register_forward_pre_hook(observer(layer))
            stack.callback(handle.remove)
        forward()
    if len(result) != len(modules):
        raise ValueError("Not all requested routers ran")
    return result


def _checked(x):
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 1e12:
        raise ValueError("Nonfinite or out-of-range input or weight")
    return x.astype(float, copy=False)


def route(scores, k):
    ids = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    top = np.take_along_axis(scores, ids, axis=1)
    w = np.exp(top - top[:, :1])
    weights = np.zeros_like(scores, dtype=float)
    np.put_along_axis(weights, ids, w / w.sum(axis=1, keepdims=True), axis=1)
    return ids, weights


def mixtures(cp, base, x, weights):
    # Group by expert across all conditions. Avoid materializing [items,experts,width].
    y = np.zeros((len(weights), *x.shape), dtype=float)
    for j in np.flatnonzero(np.any(weights != 0, axis=(0, 1))):
        w = weights[:, :, j]
        ix = np.flatnonzero(np.any(w != 0, axis=0))
        packed = _checked(cp.read(base + "experts.gate_up_proj", expert=int(j)))
        down = _checked(cp.read(base + "experts.down_proj", expert=int(j)))
        g, u = np.split(x[ix] @ packed.T, 2, axis=1)
        silu = g * np.exp(-np.logaddexp(0, -g))
        values = (silu * u) @ down.T
        for i, coeff in enumerate(w):
            y[i, ix] += coeff[ix, None] * values
    if not np.isfinite(y).all():
        raise ValueError("Invalid output")
    return y


def analyze(cp, layer, x, k, target, factor, controls):
    base = PREFIX.format(layer)
    router = _checked(cp.read(base + "gate.weight"))
    norms = np.linalg.norm(router, axis=1)
    scores = x @ router.T
    original, baseline = route(scores, k)
    hits = np.bincount(original.ravel(), minlength=len(router))
    if not norms[target]:
        raise ValueError("Zero target row")
    size = (1 - factor) * norms[target]
    # Match exposure first; use norm distance and ID to break ties. No outcome matching.
    eligible = [j for j, v in enumerate(norms) if j != target and v >= size and v > 0]
    eligible.sort(
        key=lambda j: (
            abs(int(hits[j]) - int(hits[target])),
            abs(norms[j] - norms[target]),
            j,
        )
    )
    if len(eligible) < controls:
        raise ValueError("Not enough non-reversing controls")
    plans = []
    dispatch = [baseline]
    for j in [target, *eligible[:controls]]:
        scale = float(factor if j == target else 1 - size / norms[j])
        changed = scores.copy()
        changed[:, j] *= scale
        ids, w = route(changed, k)
        dispatch.append(w)
        flips = np.any(np.sort(original, axis=1) != np.sort(ids, axis=1), axis=1)
        plans.append(
            {
                "expert": j,
                "factor": scale,
                "delta_l2": float((1 - scale) * norms[j]),
                "before": int(hits[j]),
                "after": int((ids == j).sum()),
                "changed_sets": int(flips.sum()),
                "changed_winners": int((ids[:, 0] != original[:, 0]).sum()),
            }
        )
    outputs = mixtures(cp, base, x, np.stack(dispatch))
    magnitude = np.linalg.norm(outputs[0])
    for plan, y in zip(plans, outputs[1:], strict=True):
        delta = y - outputs[0]
        plan["output_delta_l2"] = float(np.linalg.norm(delta))
        plan["relative_shift"] = (
            float(plan["output_delta_l2"] / magnitude) if magnitude else None
        )
        plan["per_input_delta_l2"] = np.linalg.norm(delta, axis=1).tolist()
    p = hits[hits > 0] / original.size
    return {
        "layer": layer,
        "baseline_top_k": original.tolist(),
        "input_sha256": hashlib.sha256(
            x.astype("<f8", copy=False).tobytes()
        ).hexdigest(),
        "baseline_output_l2": float(magnitude),
        "selected_experts": len(p),
        "entropy_bits": float(-p @ np.log2(p)),
        "target": plans[0],
        "controls": plans[1:],
        "control_median_delta_l2": float(
            np.median([q["output_delta_l2"] for q in plans[1:]])
        ),
    }


def replay(
    root,
    output,
    *,
    layers=(8, 13, 35),
    expert=27,
    start=None,
    count=256,
    controls=8,
    factor=0.9,
    captures=None,
):
    if start is None:
        start = 0 if captures is not None else 512
    output = output.resolve()
    if output.exists() or any(
        output.is_relative_to(path.resolve())
        for path in (root, captures)
        if path is not None
    ):
        raise ValueError("Use a new output outside input directories")
    cp = Checkpoint(root)
    depth, n, k, _ = layout(cp)
    if not (
        1 <= len(layers) <= 8
        and all(type(i) is int and 0 <= i < depth for i in layers)
        and len(set(layers)) == len(layers)
        and type(expert) is int
        and 0 <= expert < n
        and type(count) is int
        and 1 <= count <= 256
        and type(start) is int
        and start >= 0
        and type(controls) is int
        and 2 <= controls <= min(16, n - 1)
        and type(factor) in (int, float)
        and 0 <= factor <= 1
        and k <= 32
    ):
        raise ValueError("Invalid replay settings")
    source = Checkpoint(captures) if captures is not None else cp
    names = [f"router_input.{i}" if captures is not None else EMBED for i in layers]
    width = cp.tensors[EMBED].shape[1]
    if width * count * (controls + 2) > 16000000:
        raise ValueError("Replay memory limit")
    for name in names:
        t = source.tensors.get(name)
        if (
            not t
            or t.dtype not in {"BF16", "F16", "F32", "F64"}
            or len(t.shape) != 2
            or t.shape[1] != width
            or t.shape[0] < start + count
        ):
            raise ValueError("Missing or incompatible input window: " + name)
    results = []
    for layer, name in zip(layers, names, strict=True):
        x = _checked(source.read(name, rows=[start, start + count]))
        results.append(analyze(cp, layer, x, k, expert, factor, controls))
    if Checkpoint(root).identity != cp.identity or (
        captures is not None and Checkpoint(captures).identity != source.identity
    ):
        raise ValueError("Source changed during replay")
    report = {
        "schema": "weightlab.functional.v1",
        "checkpoint": cp.identity,
        "identity_scope": cp.summary()["identity_scope"],
        "input_kind": "supplied router inputs"
        if captures is not None
        else "raw embedding rows",
        "source_identity": source.identity,
        "input_names": names,
        "start": start,
        "count": count,
        "top_k": k,
        "scope": "FP64 isolated routed branch; gate then up, SiLU, normalized top-k softmax. No shared branch, adapter, residual, contextual forward or task scoring.",
        "matching": "nearest baseline hit count then closest router norm then ID; same absolute router row L2 edit, no sign reversal",
        "layers": results,
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(text, encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[8, 13, 35])
    parser.add_argument("--captures", type=Path)
    for key, default in [
        ("expert", 27),
        ("start", None),
        ("count", 256),
        ("controls", 8),
    ]:
        parser.add_argument("--" + key, type=int, default=default)
    parser.add_argument("--factor", type=float, default=0.9)
    args = parser.parse_args()
    report = replay(**vars(args))
    for r in report["layers"]:
        print(r["layer"], r["target"]["changed_sets"], r["target"]["relative_shift"])


if __name__ == "__main__":
    main()
