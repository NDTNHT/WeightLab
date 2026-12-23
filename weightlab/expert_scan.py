"""Scan packed main-language experts, not the MTP predictor or shared experts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .checkpoint import MAX_ELEMENTS, Checkpoint

EMBED = "model.language_model.embed_tokens.weight"
PREFIX = "model.language_model.layers.{}.mlp."


def membership(scores, order, k, factor):
    # Scaling just one logit changes membership iff it crosses the kth
    # competitor excluding itself. Stable sorting breaks ties by expert ID.
    selected = np.zeros_like(scores, dtype=bool)
    np.put_along_axis(selected, order[:, :k], True, axis=1)
    rival = np.where(selected, order[:, k : k + 1], order[:, k - 1 : k])
    threshold = np.take_along_axis(scores, rival, axis=1)
    scaled = scores * factor
    after = (scaled > threshold) | (
        (scaled == threshold) & (np.arange(scores.shape[1]) < rival)
    )
    return selected.sum(0), after.sum(0), (selected != after).sum(0)


def neighbors(features):
    norms = np.linalg.norm(features, axis=1)
    valid = norms > 0
    unit = features / np.where(valid, norms, 1)[:, None]
    cos = np.clip(unit @ unit.T, -1, 1)
    cos[~valid, :] = -np.inf
    cos[:, ~valid] = -np.inf
    np.fill_diagonal(cos, -np.inf)
    for i, j in enumerate(cos.argmax(1)):
        yield (int(j), float(cos[i, j])) if np.isfinite(cos[i, j]) else (None, None)


def projections(cp, base, rows, width):
    # Stream in shard order. Compare full per-hidden-coordinate energy profiles,
    # invariant to permutations of the intermediate channels.
    profiles = {key: np.empty((len(rows), width)) for key in ("gate", "up", "down")}
    for suffix, parts in [("gate_up_proj", ("gate", "up")), ("down_proj", ("down",))]:
        for i, row in enumerate(rows):
            matrix = cp.read(base + "experts." + suffix, expert=i)
            if not np.isfinite(matrix).all():
                raise ValueError(f"Nonfinite projection at {base}{i}")
            for part, m in zip(parts, np.split(matrix, len(parts)), strict=True):
                v = m.T if part == "down" else m
                energy = np.einsum("ij,ij->j", v, v, dtype=np.float64)
                profiles[part][i] = np.sqrt(energy)
                row[part + "_norm"] = float(np.sqrt(energy.sum()))
    for part, data in profiles.items():
        for row, (other, cos) in zip(rows, neighbors(data), strict=True):
            row[part + "_peer"] = other
            row[part + "_profile_cosine"] = cos


def layout(cp):
    a = cp.summary()["architecture"]
    dims = [
        a.get(key)
        for key in (
            "num_hidden_layers",
            "num_experts",
            "hidden_size",
            "moe_intermediate_size",
            "num_experts_per_tok",
        )
    ]
    if not all(type(v) is int and v > 0 for v in dims):
        raise ValueError("Missing or invalid MoE dimensions")
    layers, n, d, h, k = dims
    if (
        layers > 128
        or n > 512
        or d > 8192
        or k >= n
        or max(n * d, 2 * d * h) > MAX_ELEMENTS
    ):
        raise ValueError("Unsupported expert layout or scan limit")

    def check(name, shape):
        tensor = cp.tensors.get(name)
        if (
            not tensor
            or tensor.shape != shape
            or tensor.dtype not in {"BF16", "F16", "F32"}
        ):
            raise ValueError("Expected aligned floating-point tensor: " + name)

    if EMBED not in cp.tensors or len(cp.tensors[EMBED].shape) != 2:
        raise ValueError("Missing embedding table")
    vocab = cp.tensors[EMBED].shape[0]
    check(EMBED, (vocab, d))
    for layer in range(layers):
        base = PREFIX.format(layer)
        check(base + "gate.weight", (n, d))
        check(base + "experts.gate_up_proj", (n, 2 * h, d))
        check(base + "experts.down_proj", (n, d, h))
    return layers, n, k, vocab


def scan(root, output, *, count=256, start=0, factor=0.9):
    output = output.resolve()
    if output.exists() or output.is_relative_to(root.resolve()):
        raise ValueError("Use a new output directory outside the checkpoint")
    cp = Checkpoint(root)
    layers, _, k, vocab = layout(cp)
    if not (
        type(start) is int
        and type(count) is int
        and 1 <= count <= 256
        and 0 <= start <= vocab - 2 * count
        and 0 <= factor < 1
    ):
        raise ValueError("Invalid probe window or scaling factor")
    probes = [
        cp.read(EMBED, rows=[s, s + count]).astype(float)
        for s in (start, start + count)
    ]
    results = []
    summaries = []
    for layer in range(layers):
        base = PREFIX.format(layer)
        router = cp.read(base + "gate.weight").astype(float)
        rows = [
            {"layer": layer, "expert": i, "router_norm": float(norm)}
            for i, norm in enumerate(np.linalg.norm(router, axis=1))
        ]
        summary = {
            "layer": layer,
            "router_mean": float(router.mean()),
            "router_std": float(router.std()),
        }
        for tag, x in zip(("screen", "repeat"), probes, strict=True):
            scores = x @ router.T
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite router scores")
            order = np.argsort(-scores, axis=1, kind="stable")
            hits, after, flips = membership(scores, order, k, factor)
            winners = membership(scores, order, 1, factor)[2]
            p = hits[hits > 0] / (count * k)
            summary.update(
                {
                    tag + "_selected": len(p),
                    tag + "_entropy_bits": float(-p @ np.log2(p)),
                    tag + "_max_hits": int(hits.max()),
                    tag + "_set_changes": int(flips.sum()),
                    tag + "_winner_changes": int(winners.sum()),
                }
            )
            for i, row in enumerate(rows):
                row.update(
                    {
                        tag + "_hits": int(hits[i]),
                        tag + "_edited_hits": int(after[i]),
                        tag + "_changes": int(flips[i]),
                        tag + "_winner_changes": int(winners[i]),
                    }
                )
        projections(cp, base, rows, router.shape[1])
        for key in ("router", "gate", "up", "down"):
            norms = [row[key + "_norm"] for row in rows]
            for label, val in zip(
                ("min", "median", "max"),
                np.percentile(norms, [0, 50, 100]),
                strict=True,
            ):
                summary[key + "_norm_" + label] = float(val)
        results.extend(rows)
        summaries.append(summary)
        print(f"Layer {layer + 1}/{layers} complete", flush=True)
    if Checkpoint(root).identity != cp.identity:
        raise ValueError("Checkpoint changed during scan")
    candidates = sorted(
        (r for r in results if r["screen_changes"]), key=lambda r: -r["screen_changes"]
    )[:10]
    report = {
        "schema": "weightlab.expert_scan.v1",
        "checkpoint": cp.summary(),
        "scope": "Independent raw embedding probes, not contextual inference. Assumes contiguous gate then up. Profile cosine compares hidden-axis L2 magnitudes, not signed weights.",
        "layers": layers,
        "positions": len(results),
        "top_k": k,
        "factor": factor,
        "start": start,
        "count_per_window": count,
        "precision": "float64",
        "candidates_by_screen_changes": candidates,
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    output.mkdir(parents=True, exist_ok=False)
    for filename, table in [("experts.csv", results), ("layers.csv", summaries)]:
        with (output / filename).open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    (output / "report.json").write_text(text, encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--factor", type=float, default=0.9)
    result = scan(**vars(parser.parse_args()))
    print("Expert positions:", result["positions"])


if __name__ == "__main__":
    main()
