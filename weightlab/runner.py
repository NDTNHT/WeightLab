"""Offline top-k router replay. No tokenizer, model imports or checkpoint writes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from .checkpoint import MAX_ELEMENTS, Checkpoint
from .experiments import Lab
from .expert_scan import routing_top_k
from .limits import MAX_EXPERTS, MAX_PROBE_ROWS, MAX_ROUTER_WIDTH
from .manifests import Grade, Manifest, create, export, record


def replay(
    root,
    output,
    *,
    router,
    embedding,
    tokens,
    expert,
    factor,
    top_k=None,
    seed=42,
    controls=None,
):
    cp = Checkpoint(root)
    output = output.resolve()
    if output.is_relative_to(root.resolve()) or output.exists():
        raise ValueError("Choose a new output directory outside checkpoint")
    if router not in cp.tensors or embedding not in cp.tensors:
        raise ValueError("Unknown tensor")
    gate, table = cp.tensors[router], cp.tensors[embedding]
    if (
        len(gate.shape) != 2
        or len(table.shape) != 2
        or gate.shape[1] != table.shape[1]
        or any(t.dtype not in {"BF16", "F16", "F32", "F64"} for t in (gate, table))
    ):
        raise ValueError("Expected aligned floating point matrices")
    count, width = gate.shape
    top_k = routing_top_k(cp, top_k)
    if controls is None:
        controls = min(8, count - 1)
    if not (
        1 <= len(tokens) <= MAX_PROBE_ROWS
        and len(set(tokens)) == len(tokens)
        and all(type(i) is int and 0 <= i < table.shape[0] for i in tokens)
    ):
        raise ValueError("Provide 1-256 distinct valid token IDs")
    if not (
        type(expert) is int
        and 0 <= expert < count
        and 1 <= top_k < count
        and type(controls) is int
        and 1 <= controls <= min(32, count - 1)
        and type(factor) in (int, float)
        and 0 <= factor < 1
        and 0 <= seed < 2**32
        and count <= MAX_EXPERTS
        and width <= MAX_ROUTER_WIDTH
        and count * width <= MAX_ELEMENTS
        and width * len(tokens) <= MAX_ELEMENTS
    ):
        raise ValueError("Invalid router settings or work limit")
    w = cp.region(router).astype(np.float32)
    x = np.vstack(
        [cp.region(embedding, [[i, i + 1], [0, width]]) for i in tokens]
    ).astype(np.float32)
    if not np.isfinite(w).all() or not np.isfinite(x).all():
        raise ValueError("Nonfinite weights")
    norms = np.linalg.norm(w.astype(float), axis=1)
    size = (1 - factor) * norms[expert]
    eligible = np.flatnonzero((np.arange(count) != expert) & (norms > 0))
    if not size or len(eligible) < controls:
        raise ValueError("Insufficient nonzero rows")
    rows = (
        np.random.default_rng(seed).choice(eligible, controls, replace=False).tolist()
    )
    spec = {
        "schema": "weightlab.router.v1",
        "router": router,
        "embedding": embedding,
        "tokens": tokens,
        "expert": expert,
        "factor": factor,
        "top_k": top_k,
        "seed": seed,
        "controls": rows,
        "weights_sha256": hashlib.sha256(w.tobytes()).hexdigest(),
        "inputs_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
    }
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    ids = [str(i) for i in tokens]
    plan = Manifest(
        model_revision=cp.identity,
        tokenizer_revision="none: raw token IDs",
        dataset="embedding rows, not contextual states",
        dataset_revision=key,
        split="development",
        item_ids=ids,
        seed=seed,
        precision="FP32",
        grading_rule="top-k membership unchanged vs unmodified router; NOT answer accuracy",
        intervention=f"router row {expert} scaled by {factor}; plan {key}",
    )
    with np.errstate(over="raise", invalid="raise"):
        baseline = x @ w.T

        def rank(z):
            return np.argsort(-z, axis=1, kind="stable")[:, :top_k]

        original = rank(baseline)

        def trial(row):
            delta = (-size / norms[row] * w[row].astype(float)).astype(np.float32)
            change = np.linalg.norm(delta.astype(float))
            if not np.isclose(change, size, rtol=1e-5, atol=0):
                raise ValueError("Unrepresentable intervention")
            z = baseline.copy()
            z[:, row] += x @ delta
            after = rank(z)
            changed = np.any(
                np.sort(after, axis=1) != np.sort(original, axis=1), axis=1
            )
            return (
                z,
                changed,
                {
                    "row": row,
                    "baseline_selections": int((original == row).sum()),
                    "edited_selections": int((after == row).sum()),
                    "weight_delta_l2": float(change),
                    "changed_sets": int(changed.sum()),
                    "changed_winners": int((after[:, 0] != original[:, 0]).sum()),
                    "mean_absolute_logit_shift": float(
                        np.abs(z[:, row] - baseline[:, row]).mean()
                    ),
                },
            )

        edited, changed, target = trial(expert)
        comparisons = [trial(i)[2] for i in rows]
    output.mkdir(parents=True, exist_ok=False)
    lab = Lab(cp, output / "records.sqlite")
    mid = create(lab, plan)["manifest_id"]
    grades = {
        k: Grade(baseline=True, edited=not flip)
        for k, flip in zip(ids, changed, strict=True)
    }
    oid = record(lab, mid, grades)["outcome_id"]
    path = output / "captures"
    path.mkdir()
    save_file(
        {"inputs": x, "baseline": baseline, "edited": edited},
        str(path / "router.safetensors"),
    )
    result = {
        "scope": "isolated router on embedding rows; no attention, normalization, adapter application or full language-model inference",
        "checkpoint": cp.summary(),
        "spec": spec,
        "baseline_top_k": original.tolist(),
        "edited_top_k": rank(edited).tolist(),
        "target": target,
        "controls": comparisons,
        "experiment": export(lab, mid, oid),
    }
    (output / "report.json").write_text(
        json.dumps(result, allow_nan=False, indent=2), encoding="utf-8"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--router", required=True)
    parser.add_argument("--embedding", required=True)
    parser.add_argument("--tokens", type=int, nargs="+", required=True)
    parser.add_argument("--expert", type=int, required=True)
    for name, default in [
        ("top-k", None),
        ("seed", 42),
        ("controls", None),
    ]:
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--factor", type=float, required=True)
    result = replay(**vars(parser.parse_args()))
    print(json.dumps(result["target"]))


if __name__ == "__main__":
    main()
