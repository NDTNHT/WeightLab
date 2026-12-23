"""Offline local Phase 7 prefill and one-token greedy decoding."""

import time

import torch

from .checkpoint import Checkpoint
from .confirm_gpu import save
from .reliability import TEMPS, THRESHOLD, items, prompt, summarize
from .swift_prefill import LANG, m, setup
from .swift_settings import single_tokens


def decode(shards, c, hidden):
    with torch.device("meta"):
        mixer = m.Qwen4MoeTextGatedResidual(c, use_combine=False)
    mixer = shards.fill(mixer, LANG + "hyper_connection_mixer.")
    x = mixer(hidden.to(shards.device)).float()
    weights = shards.get("lm_head.weight")
    best = torch.full((len(x),), -torch.inf, device=shards.device)
    ids = torch.zeros(len(x), dtype=torch.long, device=shards.device)
    for offset in range(0, len(weights), 8192):
        w = weights[offset : offset + 8192].to(shards.device).float()
        scores = torch.nn.functional.linear(x, w)
        if not scores.isfinite().all():
            raise ArithmeticError("Nonfinite vocabulary scores")
        v, i = scores.max(1)
        ids = torch.where(v > best, i + offset, ids)
        best = torch.maximum(v, best)
    return ids.tolist()


def inputs(shards, tok, rows):
    groups = {
        f"order{i}": [prompt(row, i, options=shards.options) for row in rows]
        for i in range(4)
    }
    for mode in ("lines", "no_cue", "direct"):
        groups[mode] = [prompt(row, mode=mode, options=shards.options) for row in rows]
    seq = []
    for group in groups.values():
        seq.extend(shards.options.encode(tok, group))
    single_tokens(tok, "ABCD0123456789")
    ids, ends = shards.inputs(seq, tok)
    return ids, ends, list(groups)


@torch.inference_mode()
def evaluate(root, output, *, options=None):
    start = time.monotonic()
    cp = Checkpoint(root)
    shards, c, tok = setup(cp, options)
    opts = shards.options
    opts.observed(c, reliability=True)
    rows = items(opts.reliability_per_family)
    n = len(rows)
    ids, ends, names = inputs(shards, tok, rows)
    labels = single_tokens(tok)
    output.mkdir(parents=True, exist_ok=False)
    save(
        output / "protocol.json",
        {
            "items": rows,
            "modes": names,
            "blocks": opts.bypass_layers,
            "threshold": THRESHOLD,
            "temperature_grid": TEMPS,
            "edit": [opts.layer, opts.expert, opts.factor],
            "checkpoint": cp.identity,
            **shards.metrics(),
            "torch": str(torch.__version__),
        },
    )
    rope = m.Qwen4MoeTextRotaryEmbedding(c).to(shards.device)
    head = shards.head(c, labels)
    states = [shards.initial(v) for v in ids.split(n)]
    at = torch.arange(n), ends[:n]
    branches = {}
    lens = []
    for i in range(c.num_hidden_layers):
        layer = shards.layer(c, i)
        old = states[0]
        for j in range(len(states)):
            tokens = ids[j * n : (j + 1) * n]
            states[j] = shards.forward(layer, rope, states[j], tokens, False)[0]
        canonical = states[0]
        for name, x in list(branches.items()):
            branches[name] = shards.forward(layer, rope, x, ids[:n], False)[0]
        if i == opts.layer:
            row = layer.mlp.gate.weight[opts.expert]
            prior = row.clone()
            try:
                row.copy_(prior.float() * opts.factor)
                branches["global"] = shards.forward(layer, rope, old, ids[:n], False)[0]
            finally:
                row.copy_(prior)
            del row
            branches["last_only"] = canonical.clone()
            branches["last_only"][at] = branches["global"][at]
        if i in opts.bypass_layers:
            branches[f"bypass{i}"] = canonical.clone()
            branches[f"bypass{i}"][at] = old[at]
        if i == opts.layer:
            branches["sham"] = canonical.clone()
        lens.append(head(canonical[at].to(shards.device)).cpu().tolist())
        del layer, old
        if i % 5 == 4:
            print(
                "block", i + 1, "seconds", round(time.monotonic() - start), flush=True
            )
    scores = {}
    for j, name in enumerate(names[:-1]):
        pos = torch.arange(n), ends[j * n : (j + 1) * n]
        scores[name] = head(states[j][pos].to(shards.device)).cpu().tolist()
    for name, x in branches.items():
        scores[name] = head(x[at].to(shards.device)).cpu().tolist()
    if scores["sham"] != scores["order0"] or lens[-1] != scores["order0"]:
        raise ValueError("Readout or sham mismatch")
    ids_out = decode(shards, c, states[-1][torch.arange(n), ends[-n:]])
    if Checkpoint(root).identity != cp.identity:
        raise ValueError("Checkpoint changed")
    data = {
        "per_family": opts.reliability_per_family,
        "items": rows,
        "scores": scores,
        "direct_ids": ids_out,
        "direct": [tok.decode([i], skip_special_tokens=False) for i in ids_out],
        "lens": lens,
    }
    summary = summarize(data)
    summary.update(
        seconds=time.monotonic() - start,
        **shards.metrics(),
    )
    save(output / "predictions.json", data)
    save(output / "summary.json", summary)
    print("done", summary["seconds"], flush=True)
