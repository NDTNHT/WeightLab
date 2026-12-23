"""Offline local Phase 7 prefill and one-token greedy decoding."""

import time

import torch
from tokenizers import Tokenizer

from .checkpoint import Checkpoint
from .confirm_gpu import save
from .reliability import SKIPS, TEMPS, THRESHOLD, N, items, prompt, summarize
from .swift_prefill import DEV, LANG, Shards, config, forward, m


def decode(shards, c, hidden):
    # Unrestricted FP32 argmax. Keep only one output projection tile on device.
    with torch.device("meta"):
        mixer = m.Qwen4MoeTextGatedResidual(c, use_combine=False)
    mixer = shards.fill(mixer, LANG + "hyper_connection_mixer.")
    x = mixer(hidden.to(DEV)).float()
    weights = shards.get("lm_head.weight")
    best = torch.full((len(x),), -torch.inf, device=DEV)
    ids = torch.zeros(len(x), dtype=torch.long, device=DEV)
    for offset in range(0, len(weights), 8192):
        w = weights[offset : offset + 8192].to(DEV).float()
        scores = torch.nn.functional.linear(x, w)
        if not scores.isfinite().all():
            raise ArithmeticError("Nonfinite vocabulary scores")
        v, i = scores.max(1)
        ids = torch.where(v > best, i + offset, ids)
        best = torch.maximum(v, best)
    return ids.tolist()


def inputs(tok, rows):
    groups = {f"order{i}": [prompt(row, i) for row in rows] for i in range(4)}
    for mode in ("lines", "no_cue", "direct"):
        groups[mode] = [prompt(row, mode=mode) for row in rows]
    seq = []
    for group in groups.values():
        seq.extend(tok.encode(s, add_special_tokens=False).ids for s in group)
    if len(seq) != 7 * N or N % 16 or not all(0 < len(v) <= 96 for v in seq):
        raise ValueError("Unexpected batch dimensions")
    for ch in "ABCD0123456789":
        if len(tok.encode(ch, add_special_tokens=False).ids) != 1:
            raise ValueError("Expected single token labels and digits")
    ids = torch.tensor([v + [248044] * (96 - len(v)) for v in seq])
    ends = torch.tensor([len(v) - 1 for v in seq])
    return ids, ends, list(groups)


@torch.inference_mode()
def evaluate(root, output):
    start = time.monotonic()
    cp = Checkpoint(root)
    if (
        cp.identity
        != "c22f21a0ad67c6e1b71e910908eb8a630922c588c696f2c4bf6843d172f13b91"
    ):
        raise ValueError("Wrong snapshot")
    torch.set_num_threads(4)
    rows = items()
    tok = Tokenizer.from_file(str(root / "tokenizer-compat/tokenizer.json"))
    ids, ends, names = inputs(tok, rows)
    labels = [tok.encode(v, add_special_tokens=False).ids[0] for v in "ABCD"]
    output.mkdir(parents=True, exist_ok=False)
    save(
        output / "protocol.json",
        {
            "items": rows,
            "modes": names,
            "blocks": SKIPS,
            "threshold": THRESHOLD,
            "temperature_grid": TEMPS,
            "edit": [13, 27, 0.9],
            "checkpoint": cp.identity,
            "gpu": torch.cuda.get_device_name(0),
            "torch": str(torch.__version__),
        },
    )
    shards = Shards(cp)
    c = config(root)
    rope = m.Qwen4MoeTextRotaryEmbedding(c).to(DEV)
    head = shards.head(c, labels)
    emb = shards.get(LANG + "embed_tokens.weight")
    states = [emb[v].repeat(1, 1, 4) for v in ids.split(N)]
    at = torch.arange(N), ends[:N]
    branches = {}
    lens = []
    for i in range(c.num_hidden_layers):
        layer = shards.layer(c, i)
        old = states[0]
        for j in range(len(states)):
            tokens = ids[j * N : (j + 1) * N]
            states[j] = forward(layer, rope, states[j], tokens, False)[0]
        canonical = states[0]
        for name, x in list(branches.items()):
            branches[name] = forward(layer, rope, x, ids[:N], False)[0]
        if i == 13:
            row = layer.mlp.gate.weight[27]
            prior = row.clone()
            try:
                row.copy_(prior.float() * 0.9)
                branches["global"] = forward(layer, rope, old, ids[:N], False)[0]
            finally:
                row.copy_(prior)
            del row
            branches["last_only"] = canonical.clone()
            branches["last_only"][at] = branches["global"][at]
        if i in SKIPS:
            # Replace only the final valid position by its input, not the entire sequence.
            branches[f"bypass{i}"] = canonical.clone()
            branches[f"bypass{i}"][at] = old[at]
        if i == 35:
            branches["sham"] = canonical.clone()
        lens.append(head(canonical[at].to(DEV)).cpu().tolist())
        del layer, old
        if i % 5 == 4:
            print(
                "block", i + 1, "seconds", round(time.monotonic() - start), flush=True
            )
    scores = {}
    for j, name in enumerate(names[:-1]):
        pos = torch.arange(N), ends[j * N : (j + 1) * N]
        scores[name] = head(states[j][pos].to(DEV)).cpu().tolist()
    for name, x in branches.items():
        scores[name] = head(x[at].to(DEV)).cpu().tolist()
    if scores["sham"] != scores["order0"] or lens[-1] != scores["order0"]:
        raise ValueError("Readout or sham mismatch")
    ids_out = decode(shards, c, states[-1][torch.arange(N), ends[-N:]])
    if Checkpoint(root).identity != cp.identity:
        raise ValueError("Checkpoint changed")
    data = {
        "items": rows,
        "scores": scores,
        "direct_ids": ids_out,
        "direct": [tok.decode([i], skip_special_tokens=False) for i in ids_out],
        "lens": lens,
    }
    summary = summarize(data)
    summary.update(
        seconds=time.monotonic() - start,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    save(output / "predictions.json", data)
    save(output / "summary.json", summary)
    print("done", summary["seconds"], flush=True)
