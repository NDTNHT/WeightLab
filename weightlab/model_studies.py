"""Offline studies of decoder residual updates for local causal language models."""

import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from .block_replay import ReplayPlan
from .confirm import DOMAINS, bank, paired, rotate
from .contextual import grade, questions
from .reliability import TEMPS, THRESHOLD, items, summarize


def _write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)


def _prompt(row, shift=0, lines=False):
    choices = row["options"][shift:] + row["options"][:shift]
    sep = "\n" if lines else " "
    labels = sep.join(f"{ch}. {v}" for ch, v in zip("ABCD", choices, strict=True))
    return row["stem"] + "\n" + labels + "\nAnswer with just the letter."


def _plan(layer, factor, scope="all"):
    return ReplayPlan(block=layer, operation="residual", value=factor, scope=scope)


def _score(runtime, rows, plans, capture=()):
    prompts = [r["prompt"] if "prompt" in r else _prompt(r) for r in rows]
    keys = [r["key"] for r in rows]
    base = runtime.run(prompts, capture=capture)
    scores = {"baseline": grade(base["logits"], keys)}
    for name, plan in plans.items():
        result = runtime.run(prompts, plan)
        scores[name] = grade(result["logits"], keys)
        if plan.value == 1 and scores[name] != scores["baseline"]:
            raise ValueError("Identity residual replay differs from baseline")
    return scores, base.get("captures", {})


def _contextual(runtime, output, protocol):
    opts = runtime.options
    rows = questions(opts.pilot_count)
    layers = sorted(set(opts.capture_layers) | {opts.layer})
    plans = {
        "sham": _plan(opts.layer, 1),
        "target": _plan(opts.layer, opts.factor),
    }
    scores, captures = _score(runtime, rows, plans, layers)
    if set(captures) != set(layers):
        raise ValueError("Incomplete decoder input captures")
    arrays = {}
    for layer, value in captures.items():
        x = np.asarray(value)
        if x.ndim != 2 or x.shape[0] != len(rows) or not np.isfinite(x).all():
            raise ValueError("Invalid decoder input capture")
        arrays[f"block_input.{layer}"] = np.ascontiguousarray(x)
    folder = output / "captures"
    folder.mkdir()
    save_file(arrays, str(folder / "inputs.safetensors"))
    result = {
        "count": len(rows),
        "correct": {name: score["correct"] for name, score in scores.items()},
        "capture_kind": "last-token decoder block inputs",
        "capture_layers": layers,
        **paired(
            scores["baseline"]["answers"],
            scores["target"]["answers"],
            [r["key"] for r in rows],
        ),
    }
    _write(
        output / "report.json",
        {**protocol, **result, "questions": rows, "scores": scores},
    )
    return result


def _confirm(runtime, output, protocol):
    opts = runtime.options
    dev, test = bank(
        development_per_domain=opts.development_per_domain,
        confirmation_per_domain=opts.confirmation_per_domain,
    )
    n = len(test)
    rotations = min(opts.rotations, n)
    sweep = {f"dose{d}": _plan(opts.layer, d / 100) for d in opts.doses}
    screen, _ = _score(runtime, dev, {**sweep, "sham": _plan(opts.layer, 1)})
    best = max(sweep, key=lambda name: screen[name]["correct"])
    _write(output / "development.json", {"items": dev, "scores": screen})
    plans = {"target": _plan(opts.layer, opts.factor)}
    if plans["target"] != sweep[best]:
        plans[best] = sweep[best]
    locked = {
        **protocol,
        "primary": "target",
        "best": best,
        "n": n,
        "rotation": rotations,
        "factors": {name: p.value for name, p in plans.items()},
    }
    _write(output / "locked.json", locked)
    rows = test + [rotate(row) for row in test[:rotations]]
    scores, _ = _score(runtime, rows, plans)
    _write(output / "confirmation.json", {"items": rows, "scores": scores})
    keys = [row["key"] for row in test]
    results = {}
    for name, score in scores.items():
        answers, rotated = score["answers"][:n], score["answers"][n:]
        results[name] = {
            **paired(scores["baseline"]["answers"][:n], answers, keys),
            "correct": sum(x == y for x, y in zip(answers, keys, strict=True)),
            "domains": {
                domain: sum(
                    answers[i] == keys[i]
                    for i, row in enumerate(test)
                    if row["domain"] == domain
                )
                for domain in DOMAINS
            },
            "rotation_correct": sum(
                (x + 1) % 4 == keys[i] for i, x in enumerate(rotated)
            ),
            "consistent": sum((x + 1) % 4 == answers[i] for i, x in enumerate(rotated)),
        }
    return {"n": n, "rotation": rotations, "best": best, "results": results}


def _reliability(runtime, output, protocol):
    opts = runtime.options
    rows = items(opts.reliability_per_family)
    prompts = [_prompt(row) for row in rows]
    plans = {
        "global": _plan(opts.layer, opts.factor),
        "last_only": _plan(opts.layer, opts.factor, "last"),
        "sham": _plan(opts.layer, 1),
        **{f"bypass{i}": _plan(i, 0, "last") for i in opts.bypass_layers},
    }
    _write(
        output / "protocol.json",
        {
            **protocol,
            "items": rows,
            "threshold": THRESHOLD,
            "temperature_grid": TEMPS,
            "conditions": {
                name: {"block": p.block, "scope": p.scope, "value": p.value}
                for name, p in plans.items()
            },
        },
    )
    scores = {
        f"order{i}": runtime.run([_prompt(row, i) for row in rows])["logits"]
        for i in range(4)
    }
    scores["lines"] = runtime.run([_prompt(row, lines=True) for row in rows])["logits"]
    for name, plan in plans.items():
        scores[name] = runtime.run(prompts, plan)["logits"]
    if not np.array_equal(scores["sham"], scores["order0"]):
        raise ValueError("Identity residual replay differs from baseline")
    direct = runtime.run(
        [row["stem"] + "\nReply with one digit only." for row in rows]
    )["direct"]
    data = {
        "per_family": opts.reliability_per_family,
        "items": rows,
        "scores": scores,
        "direct": direct,
        "lens": [],
    }
    summary = summarize(data)
    _write(output / "predictions.json", data)
    summary.pop("lens", None)
    return summary


def evaluate(runtime, kind, output):
    """Evaluate paired changes without exporting prompt text or hidden states to MCP."""
    run = {
        "contextual": _contextual,
        "confirm": _confirm,
        "reliability": _reliability,
    }.get(kind)
    if run is None:
        raise ValueError("Unknown study")
    opts = runtime.options
    opts.require_intervention("transformers")
    output = Path(output).resolve()
    if output.exists() or output.is_relative_to(runtime.cp.root):
        raise ValueError("Choose a fresh output outside the checkpoint")
    layers = {opts.layer}
    if kind == "reliability":
        layers.update(opts.bypass_layers)
    if kind == "contextual":
        layers.update(opts.capture_layers)
    if any(not 0 <= layer < runtime.depth for layer in layers):
        raise ValueError("Study layer outside decoder")
    output.mkdir(parents=True, exist_ok=False)
    intervention = {"operation": "residual", "block": opts.layer, "factor": opts.factor}
    protocol = {
        "schema": f"weightlab.decoder.{kind}.v1",
        "checkpoint": runtime.cp.identity,
        "depth": runtime.depth,
        "intervention": intervention,
        "study": opts.model_dump(),
    }
    summary = run(runtime, output, protocol)
    _write(output / "summary.json", {**protocol, **summary})
    return {"intervention": intervention, **summary}
