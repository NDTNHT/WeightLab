"""CUDA prefill adapted from the local Swift pilot without pickle caches."""

import json
import time

import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from tokenizers import Tokenizer
from torch import nn
from transformers.models.qwen4_moe import modeling_qwen4_moe as m

from .checkpoint import Checkpoint
from .contextual import grade, match, questions
from .functional import route

LANG = "model.language_model."
DEV = "cuda"
BF = torch.bfloat16
LETTERS = "ABCD"


class Shards:
    def __init__(self, cp):
        self.cp = cp

    def get(self, k):
        t = self.cp.tensors[k]
        if not t.file.startswith("model") or t.dtype not in ("BF16", "I64"):
            raise ValueError(k)
        with self.cp._path(t.file).open("rb") as stream:
            if self.cp._stamp(stream) != self.cp._files[t.file]:
                raise ValueError("Checkpoint changed")
            arr = np.memmap(
                stream,
                mode="c",
                dtype="uint16" if t.dtype == "BF16" else "int64",
                offset=t.offset,
                shape=t.shape,
            )
        return torch.from_numpy(arr).view(BF if t.dtype == "BF16" else torch.long)

    def fill(self, mod, prefix):
        state = {k: self.get(prefix + k).to(DEV) for k in mod.state_dict()}
        mod.load_state_dict(state, strict=True, assign=True)
        return mod.eval()

    def layer(self, c, i):
        with torch.device("meta"):
            block = m.Qwen4MoeTextDecoderLayer(c, i)
        p = LANG + f"layers.{i}."
        if block.ple is not None:
            block.ple.ple_embedding.ngram_embedding = Lookup(
                self, p + "ple.ple_embedding.ngram_embedding."
            )
        return self.fill(block, p)

    def head(self, c, labels):
        with torch.device("meta"):
            mixer = m.Qwen4MoeTextGatedResidual(c, use_combine=False)
        mixer = self.fill(mixer, LANG + "hyper_connection_mixer.")
        out = self.get("lm_head.weight")[labels].float().to(DEV)
        return lambda x: nn.functional.linear(mixer(x).float(), out)


class Lookup(nn.Module):
    """Gather only requested rows of the 128 contiguous PLE shards."""

    def __init__(self, s, p):
        super().__init__()
        self.register_buffer("weight", torch.empty(0), persistent=False)
        self.s = s
        self.keys = [p + f"shard_{j}.weight" for j in range(128)]
        if not all(s.cp.tensors[k].shape == (1250028, 128) for k in self.keys):
            raise ValueError("Unexpected PLE layout")

    def forward(self, ids):
        u, inv = ids.cpu().flatten().unique(sorted=True, return_inverse=True)
        parts = u // 1250028
        if parts.min() < 0 or parts.max() >= 128:
            raise ValueError("Invalid PLE index")
        buf = torch.empty(len(u), 128, dtype=BF)
        for j in parts.unique().tolist():
            sel = parts == j
            buf[sel] = self.s.get(self.keys[j])[u[sel] % 1250028]
        return buf[inv].view(*ids.shape, 128).to(ids.device)


def config(ROOT):
    c = m.Qwen4MoeTextConfig.from_pretrained(str(ROOT), local_files_only=True)
    c._attn_implementation = "eager"
    c._experts_implementation = "eager"
    return c


def corpus(ROOT):
    rows = questions()
    tok = Tokenizer.from_file(str(ROOT / "tokenizer-compat/tokenizer.json"))

    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    assert all(len(encode(ch)) == 1 for ch in LETTERS)
    labels = [encode(ch)[0] for ch in LETTERS]
    start = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
    end = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    seqs = [encode(start + r["prompt"] + end) for r in rows]
    assert all(seq[-1] == encode("</think>")[0] for seq in seqs)
    return rows, seqs, labels


def forward(layer, rope, states, ids, observe):
    results = []
    inputs = []
    picks = []

    def hook(_module, args, out):
        inputs.append(args[0].reshape(-1, 2048).float().cpu())
        picks.append(out[2].reshape(-1, 8).cpu())

    handle = layer.mlp.gate.register_forward_hook(hook) if observe else None
    try:
        for batch, tokens in zip(states.split(16), ids.split(16), strict=True):
            h = batch.to(DEV)
            b, length = tokens.shape
            pos = torch.arange(length, device=DEV)[None, None, :].expand(3, b, -1)
            mask = torch.arange(length + 1, device=DEV).expand(b, -1).contiguous()
            results.append(
                layer(
                    h,
                    position_embeddings=rope(h, pos),
                    attention_mask=mask,
                    ple_input_ids=tokens.to(DEV),
                ).cpu()
            )
    finally:
        if handle is not None:
            handle.remove()
    y = torch.cat(results)
    if not y.isfinite().all():
        raise ValueError("Nonfinite states")
    if observe:
        return (
            y,
            torch.cat(inputs).view(*ids.shape, 2048),
            torch.cat(picks).view(*ids.shape, 8),
        )
    return y, None, None


@torch.inference_mode()
def evaluate(root, output):
    start = time.monotonic()
    cp = Checkpoint(root)
    if (
        cp.identity
        != "c22f21a0ad67c6e1b71e910908eb8a630922c588c696f2c4bf6843d172f13b91"
    ):
        raise ValueError("Expected reviewed Swift-Qwen4 snapshot")
    torch.set_num_threads(4)
    s = Shards(cp)
    c = config(root)
    rows, seqs, labels = corpus(root)
    if len(seqs) != 32 or max(map(len, seqs)) > 96:
        raise ValueError("Unexpected prompt shape")
    ids = torch.tensor([v + [248044] * (96 - len(v)) for v in seqs])
    ends = torch.tensor([len(v) - 1 for v in seqs])
    at = torch.arange(len(rows)), ends
    valid = torch.arange(96)[None, :] <= ends[:, None]
    states = {"baseline": s.get(LANG + "embed_tokens.weight")[ids].repeat(1, 1, 4)}
    head = s.head(c, labels)
    rope = m.Qwen4MoeTextRotaryEmbedding(c).to(DEV)
    captures = {}
    routing = {}
    edits = {}
    for i in range(c.num_hidden_layers):
        layer = s.layer(c, i)
        old = states["baseline"]
        baseline, x, picks = forward(layer, rope, old, ids, i in (8, 13, 35))
        if x is not None:
            captures[f"router_input.{i}"] = x[at].numpy()
            w = layer.mlp.gate.weight.detach().double().cpu().numpy()
            actual = picks[valid].numpy()
            replay, _ = route(x[valid].numpy().astype(float) @ w.T, 8)
            same = (np.sort(actual) == np.sort(replay)).all(1)
            routing[i] = {
                "total": len(actual),
                "same_sets": int(same.sum()),
                "last_top_k": picks[at].tolist(),
                "last_same_sets": int(same[np.cumsum(ends.numpy() + 1) - 1].sum()),
                "expert27_hits": int((actual == 27).sum()),
            }
        if i == 13:
            hits = np.bincount(actual.ravel(), minlength=256)
            gate = layer.mlp.gate.weight
            plans = [("sham", 27, 1.0), ("target", 27, 0.9)] + [
                (f"control{j}", j, f) for j, f in match(np.linalg.norm(w, axis=1), hits)
            ]
            for name, j, factor in plans:
                original = gate[j].clone()
                try:
                    gate[j].copy_(original.float() * factor)
                    delta = float((gate[j].float() - original.float()).norm())
                    y, _, changed = forward(layer, rope, old, ids, True)
                finally:
                    gate[j].copy_(original)
                states[name] = y
                flips = (changed.sort(-1).values != picks.sort(-1).values).any(-1)
                edits[name] = {
                    "row": j,
                    "factor": factor,
                    "delta_l2": delta,
                    "before": int(hits[j]),
                    "after": int((changed[valid] == j).sum()),
                    "set_changes": int(flips[valid].sum()),
                    "prompts_changed": int((flips & valid).any(1).sum()),
                    "last_changes": int(flips[at].sum()),
                    "hidden_changed": int(
                        ((y != baseline).any(-1) & valid).any(1).sum()
                    ),
                }
            del gate
        elif i > 13:
            for name in edits:
                states[name] = forward(layer, rope, states[name], ids, False)[0]
        states["baseline"] = baseline
        del layer
        print(i, round(time.monotonic() - start, 1), flush=True)
    keys = [r["key"] for r in rows]
    scores = {
        name: grade(head(h[at].to(DEV)).cpu().tolist(), keys)
        for name, h in states.items()
    }
    if Checkpoint(root).identity != cp.identity:
        raise ValueError("Checkpoint changed")
    report = {
        "schema": "weightlab.contextual.v1",
        "checkpoint": cp.identity,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "seconds": time.monotonic() - start,
        "questions": rows,
        "labels": labels,
        "sequences": seqs,
        "routing": routing,
        "edits": edits,
        "scores": scores,
    }
    text = json.dumps(report, allow_nan=False, indent=2)
    output.mkdir(parents=True, exist_ok=False)
    cap = output / "captures"
    cap.mkdir()
    save_file(captures, str(cap / "inputs.safetensors"))
    (output / "report.json").write_text(text, encoding="utf-8")
    print({k: v["correct"] for k, v in scores.items()})
