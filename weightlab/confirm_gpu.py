"""CUDA-only, same fixed model and trusted local runtime as the contextual pilot."""

import json
import time

import torch
from tokenizers import Tokenizer

from .checkpoint import Checkpoint
from .confirm import DOMAINS, bank, paired, rotate
from .contextual import grade
from .swift_prefill import DEV, LANG, Shards, config, forward, m


def encode(tok, rows):
    start = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
    end = "\nAnswer with just the letter.<|im_end|>\n<|im_start|>assistant\n<think></think>"
    seqs = []
    for row in rows:
        opts = " ".join(
            f"{ch}. {v}" for ch, v in zip("ABCD", row["options"], strict=True)
        )
        seqs.append(
            tok.encode(
                start + row["stem"] + "\n" + opts + end, add_special_tokens=False
            ).ids
        )
    length = max(96, max(map(len, seqs)))
    if length > 112 or len(rows) > 512 or len(rows) % 16:
        raise ValueError("Unexpected input shape")
    return torch.tensor([v + [248044] * (length - len(v)) for v in seqs]), torch.tensor(
        [len(v) - 1 for v in seqs]
    )


def dispatch(x, w):
    # Preserve runtime GEMM batch shape, BF16 rounding, FP32 softmax and CUDA tie handling.
    return torch.cat(
        [
            torch.nn.functional.linear(b.flatten(0, 1).to(DEV, dtype=w.dtype), w)
            .softmax(-1, dtype=torch.float)
            .topk(8)
            .indices.cpu()
            for b in x.split(16)
        ]
    ).view(*x.shape[:2], 8)


def changes(p, q, valid):
    return int(((p.sort(-1).values != q.sort(-1).values).any(-1) & valid).sum())


def controls(x, w, p, valid):
    hits = torch.bincount(p[valid].flatten(), minlength=256).tolist()

    def count(j):
        v = w.clone()
        v[j].copy_(w[j].float() * 0.9)
        return changes(p, dispatch(x, v), valid)

    counts = [count(j) for j in range(256)]
    order = sorted(
        (j for j in range(256) if j != 27),
        key=lambda j: (abs(counts[j] - counts[27]), abs(hits[j] - hits[27]), j),
    )
    return order[:2], counts


def trial(shards, c, rope, head, tok, rows, plans, screen):
    ids, ends = encode(tok, rows)
    valid = torch.arange(ids.size(1))[None, :] <= ends[:, None]
    states = {"baseline": shards.get(LANG + "embed_tokens.weight")[ids].repeat(1, 1, 4)}
    edits = {}
    parity = {}
    counts = []
    selected = []
    for i in range(c.num_hidden_layers):
        layer = shards.layer(c, i)
        old = states["baseline"]
        baseline, x, picks = forward(layer, rope, old, ids, i in (8, 13, 35))
        if x is not None:
            w = layer.mlp.gate.weight
            parity[i] = changes(picks, dispatch(x, w), valid)
            if parity[i]:
                raise ValueError("Replay mismatch")
        if i == 13:
            if screen:
                selected, counts = controls(x, w, picks, valid)
            for name, (j, factor) in plans.items():
                original = w[j].clone()
                try:
                    w[j].copy_(original.float() * factor)
                    y, _, q = forward(layer, rope, old, ids, True)
                    if changes(q, dispatch(x, w), valid):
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
        elif i > 13:
            for name in plans:
                states[name] = forward(layer, rope, states[name], ids, False)[0]
        states["baseline"] = baseline
        del layer, old
        if i % 5 == 4:
            print("screen" if screen else "confirmation", i + 1, flush=True)
    keys = [r["key"] for r in rows]
    scores = {
        name: grade(head(h[torch.arange(len(rows)), ends].to(DEV)).cpu().tolist(), keys)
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
def evaluate(root, output):
    started = time.monotonic()
    cp = Checkpoint(root)
    if (
        cp.identity
        != "c22f21a0ad67c6e1b71e910908eb8a630922c588c696f2c4bf6843d172f13b91"
    ):
        raise ValueError("Wrong snapshot")
    torch.set_num_threads(4)
    tok = Tokenizer.from_file(str(root / "tokenizer-compat/tokenizer.json"))
    labels = [tok.encode(v, add_special_tokens=False).ids for v in "ABCD"]
    if any(len(v) != 1 for v in labels) or len({v[0] for v in labels}) != 4:
        raise ValueError("Unsupported label tokenizer")
    shards = Shards(cp)
    c = config(root)
    rope = m.Qwen4MoeTextRotaryEmbedding(c).to(DEV)
    head = shards.head(c, [v[0] for v in labels])
    dev, test = bank()
    rows = test + [rotate(v) for v in test[:64]]
    encode(tok, rows)
    output.mkdir(parents=True, exist_ok=False)
    doses = {f"dose{v}": (27, v / 100) for v in (80, 90, 110, 120)}
    screen = trial(shards, c, rope, head, tok, dev, {**doses, "sham": (27, 1.0)}, True)
    save(output / "development.json", screen)
    best = max(doses, key=lambda k: screen["scores"][k]["correct"])
    plans = {
        "target": (27, 0.9),
        **{f"control{j}": (j, 0.9) for j in screen["controls"]},
    }
    if best != "dose90":
        plans[best] = doses[best]
    save(
        output / "locked.json",
        {"primary": "target", "best": best, "plans": plans, "n": 448, "rotation": 64},
    )
    result = trial(shards, c, rope, head, tok, rows, plans, False)
    if Checkpoint(root).identity != cp.identity:
        raise ValueError("Checkpoint changed")
    save(output / "confirmation.json", result)
    summary = {
        "checkpoint": cp.identity,
        "seconds": time.monotonic() - started,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "screen": {k: v["correct"] for k, v in screen["scores"].items()},
        "best": best,
        "parity": [screen["mismatches"], result["mismatches"]],
        "tokens": [screen["tokens"], result["tokens"]],
        "edits": result["edits"],
        "results": {},
    }
    keys = [row["key"] for row in test]
    for name, score in result["scores"].items():
        answers = score["answers"][:448]
        rotated = score["answers"][448:]
        summary["results"][name] = {
            **paired(result["scores"]["baseline"]["answers"][:448], answers, keys),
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
