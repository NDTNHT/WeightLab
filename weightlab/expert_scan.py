"""Scan main-language routed experts across packed and per-expert layouts."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from .checkpoint import MAX_ELEMENTS, Checkpoint, decoder_depth
from .limits import MAX_EXPERTS, MAX_PROBE_ROWS, MAX_ROUTER_WIDTH

EMBED = "model.language_model.embed_tokens.weight"
PREFIX = "model.language_model.layers.{}.mlp."


def _routers(cp):
    groups = {}
    for name in cp.tensors:
        match = re.fullmatch(
            r"((?:model\.language_model\.|language_model\.(?:model\.)?|model\.)?)layers\.(\d{1,9})\.(mlp|block_sparse_moe)\.gate\.weight",
            name,
        )
        if match:
            stem, index, kind = match.groups()
            embedding = stem + "embed_tokens.weight"
            if embedding in cp.tensors:
                key = embedding, stem + "layers.{}." + kind + "."
                groups.setdefault(key, []).append(int(index))
    if "text_config" in cp.config and any(e == EMBED for e, _ in groups):
        groups = {key: v for key, v in groups.items() if key[0] == EMBED}
    if len(groups) != 1:
        raise ValueError("Expected one aligned text embedding and router stack")
    key, indices = next(iter(groups.items()))
    return key, sorted(indices)


def router_names(cp):
    return _routers(cp)[0]


def router_layers(cp):
    return _routers(cp)[1]


def scan_count(available):
    """Keep a disjoint third window for functional replay, even on small models."""
    if available > 2 * MAX_PROBE_ROWS:
        return MAX_PROBE_ROWS
    return max(1, available // 3) if available >= 2 else 0


def routing_top_k(cp, override=None):
    """Generation top_k and routing fan-out are unrelated settings."""
    if override is not None:
        if type(override) is not int or not 1 <= override < MAX_EXPERTS:
            raise ValueError("Invalid router top_k")
        return override
    text = cp.config.get("text_config", cp.config)
    values = [
        text[key]
        for key in (
            "num_experts_per_tok",
            "num_experts_per_token",
            "moe_top_k",
            "router_top_k",
        )
        if key in text
    ]
    if not values or any(
        type(k) is not int or not 1 <= k < MAX_EXPERTS or k != values[0] for k in values
    ):
        raise ValueError(
            "Missing, conflicting or invalid routing top_k in text config. Specify top_k explicitly."
        )
    return values[0]


def membership(scores, order, k, factor):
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


def _projection_names(cp, base, index):
    prefix = base + "experts."
    layouts = []
    for ext in ("", ".weight"):
        if prefix + "gate_up_proj" + ext in cp.tensors:
            layouts.append(
                (index, (prefix + "gate_up_proj" + ext, prefix + "down_proj" + ext))
            )
        if prefix + "gate_proj" + ext in cp.tensors:
            layouts.append(
                (
                    index,
                    tuple(
                        prefix + key + ext
                        for key in ("gate_proj", "up_proj", "down_proj")
                    ),
                )
            )
    for keys in (("gate_proj", "up_proj", "down_proj"), ("w1", "w3", "w2")):
        names = tuple(f"{prefix}{index}.{key}.weight" for key in keys)
        if names[0] in cp.tensors:
            layouts.append((None, names))
    if len(layouts) != 1:
        raise ValueError(f"Missing or ambiguous projections at {prefix}{index}")
    return layouts[0]


def projection_chunks(cp, base, index, *, batch_size=1):
    """Yield aligned gate/up/down tiles, respecting the reader's element limit."""
    expert, names = _projection_names(cp, base, index)
    d, h = cp.tensors[names[-1]].shape[-2:]
    step = MAX_ELEMENTS // max(d, batch_size)
    for lo in range(0, h, step):
        hi = min(lo + step, h)
        if len(names) == 3:
            gate = cp.read(names[0], expert=expert, rows=[lo, hi])
            up = cp.read(names[1], expert=expert, rows=[lo, hi])
        elif step >= h and 2 * h * d <= MAX_ELEMENTS:
            gate, up = np.split(cp.read(names[0], expert=expert), 2)
        else:
            gate = cp.read(names[0], expert=expert, rows=[lo, hi])
            up = cp.read(names[0], expert=expert, rows=[lo + h, hi + h])
        down = cp.read(names[-1], expert=expert, cols=[lo, hi])
        yield gate, up, down


def projections(cp, base, rows, width):
    profiles = {key: np.zeros((len(rows), width)) for key in ("gate", "up", "down")}
    for i, row in enumerate(rows):
        for gate, up, down in projection_chunks(cp, base, i):
            for key, m in zip(profiles, (gate, up, down.T), strict=True):
                if not np.isfinite(m).all():
                    raise ValueError(f"Nonfinite projection at {base}{i}")
                profiles[key][i] += np.einsum("ij,ij->j", m, m, dtype=np.float64)
        for key, profile in profiles.items():
            row[key + "_norm"] = float(np.sqrt(profile[i].sum()))
    for part, data in profiles.items():
        np.sqrt(data, out=data)
        for row, (other, cos) in zip(rows, neighbors(data), strict=True):
            row[part + "_peer"] = other
            row[part + "_profile_cosine"] = cos


def normalized_routing(cp):
    cfg = cp.config.get("text_config", cp.config)
    value = cfg.get("norm_topk_prob", cfg.get("model_type") != "qwen2_moe")
    if type(value) is not bool:
        raise ValueError("Invalid norm_topk_prob")
    return value


def layout(cp, top_k=None):
    cfg = cp.config.get("text_config", cp.config)
    depth = decoder_depth(cp.config, cp.tensors)
    k = routing_top_k(cp, top_k)
    (embedding, prefix), layers = _routers(cp)
    if (
        cfg.get("scoring_func", "softmax") != "softmax"
        or cfg.get("topk_method", "greedy") != "greedy"
        or cfg.get("hidden_act", "silu") not in {"silu", "swish"}
        or cfg.get("n_group", 1) not in (None, 1)
        or cfg.get("routed_scaling_factor", 1) != 1
        or cfg.get("router_bias", False)
    ):
        raise ValueError(
            "Expected bias-free softmax routing and SiLU experts without grouping or rescaling"
        )
    normalized_routing(cp)

    def check(name, shape):
        tensor = cp.tensors.get(name)
        if (
            not tensor
            or tensor.shape != shape
            or tensor.dtype not in {"BF16", "F16", "F32", "F64"}
        ):
            raise ValueError("Expected aligned floating-point tensor: " + name)

    def expect(value, *keys):
        if any(
            key in cfg and (type(cfg[key]) is not int or cfg[key] != value)
            for key in keys
        ):
            raise ValueError(f"Configured {keys[0]} disagrees with expert layout")

    vocab, d = cp.tensors[embedding].shape
    n, _ = cp.tensors[prefix.format(layers[0]) + "gate.weight"].shape
    if (
        n > MAX_EXPERTS
        or not 0 < d <= MAX_ROUTER_WIDTH
        or k >= n
        or n * d > MAX_ELEMENTS
    ):
        raise ValueError("Unsupported expert layout or scan limit")
    expect(n, "num_experts", "num_local_experts", "n_routed_experts")
    expect(d, "hidden_size")
    check(embedding, (vocab, d))
    for layer in layers:
        base = prefix.format(layer)
        check(base + "gate.weight", (n, d))
        if (
            base + "gate.bias" in cp.tensors
            or base + "gate.e_score_correction_bias" in cp.tensors
        ):
            raise ValueError("Unsupported biased router")
        _, first = _projection_names(cp, base, 0)
        if first[-1] not in cp.tensors or not cp.tensors[first[-1]].shape:
            raise ValueError("Missing down projection")
        h = cp.tensors[first[-1]].shape[-1]
        if not 0 < h <= MAX_ELEMENTS:
            raise ValueError("Invalid expert width")
        expect(h, "moe_intermediate_size")
        if "block_sparse_moe" in base:
            expect(h, "intermediate_size")
        for i in range(n):
            expert, names = _projection_names(cp, base, i)
            if len(names) != len(first) or any(
                name.removesuffix(".weight") + ".bias" in cp.tensors for name in names
            ):
                raise ValueError("Mixed or biased expert projections")
            if expert is not None and len(names) == 2:
                check(names[0], (n, 2 * h, d))
                check(names[1], (n, d, h))
            else:
                axes = () if expert is None else (n,)
                check(names[0], (*axes, h, d))
                check(names[1], (*axes, h, d))
                check(names[2], (*axes, d, h))
    return depth, n, k, vocab


def scan(root, output, *, factor, count=None, start=0, top_k=None):
    output = output.resolve()
    if output.exists() or output.is_relative_to(root.resolve()):
        raise ValueError("Use a new output directory outside the checkpoint")
    cp = Checkpoint(root)
    depth, _, k, vocab = layout(cp, top_k)
    layers = router_layers(cp)
    if count is None and type(start) is int:
        count = scan_count(vocab - start)
    embedding, prefix = router_names(cp)
    if not (
        type(start) is int
        and type(count) is int
        and 1 <= count <= MAX_PROBE_ROWS
        and 0 <= start <= vocab - 2 * count
        and type(factor) in (int, float)
        and 0 <= factor < 1
    ):
        raise ValueError("Invalid probe window or scaling factor")
    probes = [
        cp.read(embedding, rows=[s, s + count]).astype(float)
        for s in (start, start + count)
    ]
    results = []
    summaries = []
    for layer in layers:
        base = prefix.format(layer)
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
        print(f"Layer {layer + 1}/{depth} complete", flush=True)
    if Checkpoint(root).identity != cp.identity:
        raise ValueError("Checkpoint changed during scan")
    candidates = sorted(
        (r for r in results if r["screen_changes"]), key=lambda r: -r["screen_changes"]
    )[:10]
    report = {
        "schema": "weightlab.expert_scan.v1",
        "checkpoint": cp.summary(),
        "scope": "Independent raw embedding probes, not contextual inference. Assumes contiguous gate then up. Profile cosine compares hidden-axis L2 magnitudes, not signed weights.",
        "layers": len(layers),
        "router_layers": layers,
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
    parser.add_argument("--count", type=int)
    parser.add_argument("--factor", type=float, required=True)
    parser.add_argument("--top-k", type=int)
    result = scan(**vars(parser.parse_args()))
    print("Expert positions:", result["positions"])


if __name__ == "__main__":
    main()
