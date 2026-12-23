"""Paired confirmation with the same Swift runtime as the contextual pilot."""

import json
import time

import torch

from .checkpoint import Checkpoint
from .confirm import DOMAINS, bank, paired, rotate
from .contextual import grade
from .swift_prefill import m, setup
from .swift_settings import single_tokens


def encode(shards, tok, rows):
    opts = shards.options
    seqs = []
    for row in rows:
        opts_text = " ".join(
            f"{ch}. {v}" for ch, v in zip("ABCD", row["options"], strict=True)
        )
        seqs.append(
            opts.wrap(row["stem"] + "\n" + opts_text + "\nAnswer with just the letter.")
        )
    return shards.inputs(opts.encode(tok, seqs), tok)


def dispatch(x, w, shards):
    k = shards.c.num_experts_per_tok
    return torch.cat(
        [
            torch.nn.functional.linear(
                b.flatten(0, 1).to(shards.device, dtype=w.dtype), w
            )
            .softmax(-1, dtype=torch.float)
            .topk(k)
            .indices.cpu()
            for b in x.split(shards.options.batch_size)
        ]
    ).view(*x.shape[:2], k)


def changes(p, q, valid):
    return int(((p.sort(-1).values != q.sort(-1).values).any(-1) & valid).sum())


def controls(x, w, p, valid, shards):
    target = shards.options.expert
    n = w.size(0)
    if n < 3:
        raise ValueError("Need at least two controls")
    hits = torch.bincount(p[valid].flatten(), minlength=n).tolist()

    def count(j):
        v = w.clone()
        v[j].copy_(w[j].float() * shards.options.factor)
        return changes(p, dispatch(x, v, shards), valid)

    counts = [count(j) for j in range(n)]
    order = sorted(
        (j for j in range(n) if j != target),
        key=lambda j: (abs(counts[j] - counts[target]), abs(hits[j] - hits[target]), j),
    )
    return order[:2], counts


def trial(shards, c, rope, head, tok, rows, plans, screen):
    opts = shards.options
    observed = opts.observed(c)
    ids, ends = encode(shards, tok, rows)
    valid = torch.arange(ids.size(1))[None, :] <= ends[:, None]
    states = {"baseline": shards.initial(ids)}
    edits = {}
    parity = {}
    counts = []
    selected = []
    for i in range(c.num_hidden_layers):
        layer = shards.layer(c, i)
        old = states["baseline"]
        baseline, x, picks = shards.forward(layer, rope, old, ids, i in observed)
        if x is not None:
            w = layer.mlp.gate.weight
            parity[i] = changes(picks, dispatch(x, w, shards), valid)
            if parity[i]:
                raise ValueError("Replay mismatch")
        if i == opts.layer:
            if screen:
                selected, counts = controls(x, w, picks, valid, shards)
            for name, (j, factor) in plans.items():
                original = w[j].clone()
                try:
                    w[j].copy_(original.float() * factor)
                    y, _, q = shards.forward(layer, rope, old, ids, True)
                    if changes(q, dispatch(x, w, shards), valid):
                        raise ValueError("Edit replay mismatch")
                finally:
                    w[j].copy_(original)
                states[name] = y
                edits[name] = {
                    "row": j,
                    "factor": factor,
                    "changed": changes(picks, q, valid),
                    "before": int((picks[valid] == j).sum()),
                    "after": int((q[valid] == j).sum()),
                }
        elif i > opts.layer:
            for name in plans:
                states[name] = shards.forward(layer, rope, states[name], ids, False)[0]
        states["baseline"] = baseline
        del layer, old
        if i % 5 == 4:
            print("screen" if screen else "confirmation", i + 1, flush=True)
    keys = [r["key"] for r in rows]
    scores = {
        name: grade(
            head(h[torch.arange(len(rows)), ends].to(shards.device)).cpu().tolist(),
            keys,
        )
        for name, h in states.items()
    }
    if "sham" in scores and scores["sham"] != scores["baseline"]:
        raise ValueError("Sham mismatch")
    return {
        "items": rows,
        "tokens": int(valid.sum()),
        "mismatches": parity,
        "controls": selected,
        "screen_counts": counts,
        "edits": edits,
        "scores": scores,
    }


def save(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, allow_nan=False, indent=1)


@torch.inference_mode()
def evaluate(root, output, *, options=None):
    started = time.monotonic()
    cp = Checkpoint(root)
    shards, c, tok = setup(cp, options)
    opts = shards.options
    labels = single_tokens(tok)
    rope = m.Qwen4MoeTextRotaryEmbedding(c).to(shards.device)
    head = shards.head(c, labels)
    dev, test = bank(
        development_per_domain=opts.development_per_domain,
        confirmation_per_domain=opts.confirmation_per_domain,
    )
    if opts.rotations > len(test):
        raise ValueError("Rotation count exceeds holdout")
    n = len(test)
    rows = test + [rotate(v) for v in test[: opts.rotations]]
    encode(shards, tok, rows)
    output.mkdir(parents=True, exist_ok=False)
    doses = {f"dose{v}": (opts.expert, v / 100) for v in opts.doses}
    screen = trial(
        shards, c, rope, head, tok, dev, {**doses, "sham": (opts.expert, 1.0)}, True
    )
    save(output / "development.json", screen)
    best = max(doses, key=lambda k: screen["scores"][k]["correct"])
    plans = {
        "target": (opts.expert, opts.factor),
        **{f"control{j}": (j, opts.factor) for j in screen["controls"]},
    }
    if doses[best] != plans["target"]:
        plans[best] = doses[best]
    save(
        output / "locked.json",
        {
            "primary": "target",
            "best": best,
            "plans": plans,
            "n": n,
            "rotation": opts.rotations,
            "study": opts.model_dump(),
        },
    )
    result = trial(shards, c, rope, head, tok, rows, plans, False)
    if Checkpoint(root).identity != cp.identity:
        raise ValueError("Checkpoint changed")
    save(output / "confirmation.json", result)
    summary = {
        "checkpoint": cp.identity,
        "seconds": time.monotonic() - started,
        **shards.metrics(),
        "screen": {k: v["correct"] for k, v in screen["scores"].items()},
        "best": best,
        "parity": [screen["mismatches"], result["mismatches"]],
        "tokens": [screen["tokens"], result["tokens"]],
        "edits": result["edits"],
        "results": {},
    }
    keys = [row["key"] for row in test]
    for name, score in result["scores"].items():
        answers = score["answers"][:n]
        rotated = score["answers"][n:]
        summary["results"][name] = {
            **paired(result["scores"]["baseline"]["answers"][:n], answers, keys),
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
    save(output / "summary.json", summary)
