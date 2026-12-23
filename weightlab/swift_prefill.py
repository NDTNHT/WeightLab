"""Local prefill adapted from the local Swift pilot without pickle caches."""

import json
import time

import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from tokenizers import Tokenizer
from torch import nn
from transformers.models.qwen4_moe import modeling_qwen4_moe as m

from .adapters import adapter
from .checkpoint import Checkpoint
from .contextual import grade, match, questions
from .functional import route
from .swift_settings import ple_layout, resolve, single_tokens

LANG = "model.language_model."


def setup(cp, options=None):
    backend, _, depth = adapter(cp)
    if backend != "qwen4_stream":
        raise ValueError("Expected Qwen4 streamed layout")
    options = options or resolve(depth, backend)
    if options.threads:
        torch.set_num_threads(options.threads)
    c = config(cp.root)
    shards = Shards(cp, c, options)
    tok = Tokenizer.from_file(str(options.tokenizer_file(cp.root)))
    return shards, c, tok


class Shards:
    def __init__(self, cp, c, options):
        self.cp = cp
        self.options = options
        self.device = torch.device(options.device)
        self.dtype = None if options.dtype == "auto" else getattr(torch, options.dtype)
        if self.dtype is None and self.device.type == "cpu":
            self.dtype = torch.float32
        self.c = c
        if not 0 < c.num_experts_per_tok <= c.num_experts or c.hc_count < 1:
            raise ValueError("Invalid routing or embedding configuration")

    def metrics(self):
        return {
            "device": str(self.device),
            "peak_mib": torch.cuda.max_memory_allocated(self.device) / 2**20
            if self.device.type == "cuda"
            else None,
            "study": self.options.model_dump(),
            "torch_threads": torch.get_num_threads(),
            "compute_dtype": str(
                self.dtype or self.get(LANG + "embed_tokens.weight").dtype
            ),
        }

    def inputs(self, seqs, tok):
        ids, ends = self.options.pad(seqs, self.c, tok)
        return torch.tensor(ids), torch.tensor(ends)

    def initial(self, ids):
        h = self.get(LANG + "embed_tokens.weight")[ids]
        if h.shape[-1] != self.c.hidden_size:
            raise ValueError("Embedding width disagrees with hidden size")
        return h.to(dtype=self.dtype or h.dtype).repeat(1, 1, self.c.hc_count)

    def forward(self, layer, rope, states, ids, observe):
        return forward(
            layer,
            rope,
            states,
            ids,
            observe,
            self.device,
            self.options.batch_size,
            self.c,
        )

    def get(self, k):
        t = self.cp.tensors[k]
        if t.dtype not in (
            "BF16",
            "I64",
            "F16",
            "F32",
        ):
            raise ValueError(k)
        with self.cp._path(t.file).open("rb") as stream:
            if self.cp._stamp(stream) != self.cp._files[t.file]:
                raise ValueError("Checkpoint changed")
            arr = np.memmap(
                stream,
                mode="c",
                dtype={
                    "BF16": "uint16",
                    "F16": "float16",
                    "F32": "float32",
                    "I64": "int64",
                }[t.dtype],
                offset=t.offset,
                shape=t.shape,
            )
        tensor = torch.from_numpy(arr)
        return tensor.view(torch.bfloat16) if t.dtype == "BF16" else tensor

    def fill(self, mod, prefix):
        state = {}
        for k in mod.state_dict():
            tensor = self.get(prefix + k)
            dtype = self.dtype if tensor.is_floating_point() else None
            state[k] = tensor.to(self.device, dtype=dtype or tensor.dtype)
        mod.load_state_dict(state, strict=True, assign=True)
        return mod.eval()

    def layer(self, c, i):
        with torch.device("meta"):
            block = m.Qwen4MoeTextDecoderLayer(c, i)
        p = LANG + f"layers.{i}."
        if block.ple is not None:
            block.ple.ple_embedding.ngram_embedding = Lookup(
                self,
                p + "ple.ple_embedding.ngram_embedding.",
                block.ple.ple_embedding.ngram_embedding.weight.shape,
            )
        return self.fill(block, p)

    def head(self, c, labels):
        with torch.device("meta"):
            mixer = m.Qwen4MoeTextGatedResidual(c, use_combine=False)
        mixer = self.fill(mixer, LANG + "hyper_connection_mixer.")
        out = self.get("lm_head.weight")[labels].float().to(self.device)
        return lambda x: nn.functional.linear(mixer(x).float(), out)


class Lookup(nn.Module):
    """Gather only requested rows of the contiguous PLE shards."""

    def __init__(self, s, p, shape):
        super().__init__()
        self.register_buffer("weight", torch.empty(0), persistent=False)
        self.s = s
        self.keys, self.rows, self.width = ple_layout(
            s.cp.tensors, p, getattr(s.c, "split_ngram_parts", None), shape
        )

    def forward(self, ids):
        u, inv = ids.cpu().flatten().unique(sorted=True, return_inverse=True)
        parts = u // self.rows
        if parts.min() < 0 or parts.max() >= len(self.keys):
            raise ValueError("Invalid PLE index")
        buf = torch.empty(len(u), self.width, dtype=self.s.get(self.keys[0]).dtype)
        for j in parts.unique().tolist():
            sel = parts == j
            buf[sel] = self.s.get(self.keys[j])[u[sel] % self.rows]
        return (
            buf[inv]
            .view(*ids.shape, self.width)
            .to(ids.device, dtype=self.s.dtype or buf.dtype)
        )


def config(ROOT):
    c = m.Qwen4MoeTextConfig.from_pretrained(str(ROOT), local_files_only=True)
    c._attn_implementation = "eager"
    c._experts_implementation = "eager"
    return c


def corpus(tok, options, count):
    rows = questions(count)
    labels = single_tokens(tok)
    seqs = options.encode(tok, [options.wrap(r["prompt"]) for r in rows])
    return rows, seqs, labels


def forward(layer, rope, states, ids, observe, device, batch_size, c):
    results = []
    inputs = []
    picks = []

    def hook(_module, args, out):
        if (
            args[0].shape[-1] != c.hidden_size
            or out[2].shape[-1] != c.num_experts_per_tok
            or tuple(_module.weight.shape) != (c.num_experts, c.hidden_size)
        ):
            raise ValueError("Router output shape disagrees with configuration")
        inputs.append(args[0].reshape(-1, c.hidden_size).float().cpu())
        picks.append(out[2].reshape(-1, c.num_experts_per_tok).cpu())

    handle = layer.mlp.gate.register_forward_hook(hook) if observe else None
    try:
        for batch, tokens in zip(
            states.split(batch_size), ids.split(batch_size), strict=True
        ):
            h = batch.to(device)
            b, length = tokens.shape
            pos = torch.arange(length, device=device)[None, None, :].expand(3, b, -1)
            mask = torch.arange(length + 1, device=device).expand(b, -1).contiguous()
            results.append(
                layer(
                    h,
                    position_embeddings=rope(h, pos),
                    attention_mask=mask,
                    ple_input_ids=tokens.to(device),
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
            torch.cat(inputs).view(*ids.shape, c.hidden_size),
            torch.cat(picks).view(*ids.shape, c.num_experts_per_tok),
        )
    return y, None, None


@torch.inference_mode()
def evaluate(root, output, *, options=None):
    start = time.monotonic()
    cp = Checkpoint(root)
    s, c, tok = setup(cp, options)
    opts = s.options
    observed = opts.observed(c)
    rows, seqs, labels = corpus(tok, opts, opts.pilot_count)
    ids, ends = s.inputs(seqs, tok)
    at = torch.arange(len(rows)), ends
    valid = torch.arange(ids.size(1))[None, :] <= ends[:, None]
    states = {"baseline": s.initial(ids)}
    head = s.head(c, labels)
    rope = m.Qwen4MoeTextRotaryEmbedding(c).to(s.device)
    captures = {}
    routing = {}
    edits = {}
    for i in range(c.num_hidden_layers):
        layer = s.layer(c, i)
        old = states["baseline"]
        baseline, x, picks = s.forward(layer, rope, old, ids, i in observed)
        if x is not None:
            captures[f"router_input.{i}"] = x[at].numpy()
            w = layer.mlp.gate.weight.detach().double().cpu().numpy()
            actual = picks[valid].numpy()
            replay, _ = route(
                x[valid].numpy().astype(float) @ w.T, c.num_experts_per_tok
            )
            same = (np.sort(actual) == np.sort(replay)).all(1)
            routing[i] = {
                "total": len(actual),
                "same_sets": int(same.sum()),
                "last_top_k": picks[at].tolist(),
                "last_same_sets": int(same[np.cumsum(ends.numpy() + 1) - 1].sum()),
                "target_expert": opts.expert,
                "target_hits": int((actual == opts.expert).sum()),
            }
        if i == opts.layer:
            hits = np.bincount(actual.ravel(), minlength=c.num_experts)
            gate = layer.mlp.gate.weight
            plans = [
                ("sham", opts.expert, 1.0),
                ("target", opts.expert, opts.factor),
            ] + [
                (f"control{j}", j, f)
                for j, f in match(
                    np.linalg.norm(w, axis=1), hits, opts.expert, opts.factor
                )
            ]
            for name, j, factor in plans:
                original = gate[j].clone()
                try:
                    gate[j].copy_(original.float() * factor)
                    delta = float((gate[j].float() - original.float()).norm())
                    y, _, changed = s.forward(layer, rope, old, ids, True)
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
        elif i > opts.layer:
            for name in edits:
                states[name] = s.forward(layer, rope, states[name], ids, False)[0]
        states["baseline"] = baseline
        del layer
        print(i, round(time.monotonic() - start, 1), flush=True)
    keys = [r["key"] for r in rows]
    scores = {
        name: grade(head(h[at].to(s.device)).cpu().tolist(), keys)
        for name, h in states.items()
    }
    if Checkpoint(root).identity != cp.identity:
        raise ValueError("Checkpoint changed")
    report = {
        "schema": "weightlab.contextual.v1",
        "checkpoint": cp.identity,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        **s.metrics(),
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
