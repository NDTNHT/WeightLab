"""Optional full-forward adapter for local Transformers causal language models."""

import json
import time
from contextlib import ExitStack

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING

from .adapters import adapter
from .block_replay import temporary_edit
from .checkpoint import Checkpoint
from .contextual import grade, questions


def _labels(tok):
    for prefix in ("", " "):
        pieces = [tok.encode(prefix + c, add_special_tokens=False) for c in "ABCD"]
        if all(len(p) == 1 for p in pieces):
            ids = [p[0] for p in pieces]
            if len(set(ids)) == 4 and tok.unk_token_id not in ids:
                return ids
    raise ValueError("This study needs four distinct single-token A–D labels")


def _hidden(args, kwargs):
    x = args[0] if args else kwargs.get("hidden_states")
    if not torch.is_tensor(x) or x.ndim != 3 or not x.is_floating_point():
        raise ValueError("Expected a floating [batch, sequence, hidden] decoder input")
    return x


class Runtime:
    def __init__(self, cp, options, *, require_labels=True):
        self.cp, self.options = cp, options
        _, stack, self.depth = adapter(cp)
        self.device = torch.device(options.device)
        if options.threads:
            torch.set_num_threads(options.threads)
        local = {"local_files_only": True, "trust_remote_code": False}
        if (cp.root / "adapter_config.json").exists():
            raise ValueError(
                "Use a standalone model directory without an adapter redirect"
            )
        for p in cp.root.iterdir():
            if p.is_symlink() or p.resolve().parent != cp.root:
                raise ValueError("Use a self-contained local checkpoint")
        self.tok = AutoTokenizer.from_pretrained(str(cp.root), **local)
        self.labels = _labels(self.tok) if require_labels else []
        config = AutoConfig.for_model(**cp.config)
        weights = {}
        for filename in sorted({tensor.file for tensor in cp.tensors.values()}):
            weights.update(load_file(str(cp._path(filename)), device="cpu"))
        if weights.keys() != cp.tensors.keys():
            raise ValueError("Loaded weights disagree with checkpoint inventory")
        model_cls = MODEL_FOR_CAUSAL_LM_MAPPING[type(config)]
        self.model, info = model_cls.from_pretrained(
            None,
            config=config,
            state_dict=weights,
            use_safetensors=True,
            output_loading_info=True,
            dtype=options.dtype,
            attn_implementation="eager",
            local_files_only=True,
        )
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            if info.get(key):
                raise ValueError(
                    f"Incompatible checkpoint {key}: {str(info[key])[:180]}"
                )
        self.blocks = self.model.get_submodule(stack)
        if (
            not isinstance(self.blocks, torch.nn.ModuleList)
            or len(self.blocks) != self.depth
            or len(set(self.blocks)) != self.depth
        ):
            raise ValueError(
                "Expected independently addressable decoder blocks matching checkpoint depth"
            )
        self.model.eval().to(self.device)
        self.vocab = self.model.get_input_embeddings().weight.size(0)
        if self.labels and max(self.labels) >= self.vocab:
            raise ValueError("Answer token outside model vocabulary")
        self.limit = min(
            options.max_length,
            getattr(self.model.config, "max_position_embeddings", None)
            or options.max_length,
        )
        self.pad = next(
            (
                v
                for v in (
                    self.tok.pad_token_id,
                    self.tok.eos_token_id,
                    self.tok.bos_token_id,
                    getattr(self.model.config, "pad_token_id", None),
                )
                if v is not None and 0 <= v < self.vocab
            ),
            None,
        )

    def encode(self, prompt):
        if self.tok.chat_template:
            text = self.tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            ids = self.tok.encode(text, add_special_tokens=False)
        else:
            ids = self.tok.encode(prompt)
        if not ids or len(ids) > self.limit or min(ids) < 0 or max(ids) >= self.vocab:
            raise ValueError(
                "Empty prompt, sequence limit exceeded or token outside vocabulary"
            )
        return ids

    def _batch(self, seqs, plan, capture, *, start=None, baseline=None):
        width = max(max(map(len, seqs)), self.options.pad_to or 0)
        if width > self.limit:
            raise ValueError("Padding exceeds context window")
        if self.pad is None and any(len(seq) < width for seq in seqs):
            raise ValueError("Padded batches require a valid pad, EOS or BOS token")
        ids = torch.tensor(
            [s + [self.pad] * (width - len(s)) for s in seqs], device=self.device
        )
        ends = torch.tensor([len(s) - 1 for s in seqs], device=self.device)
        at = torch.arange(len(seqs), device=self.device), ends
        mask = torch.arange(width, device=self.device)[None, :] <= ends[:, None]
        rows, states, trace = {}, {}, []
        seen = []

        def hook(i):
            def observe(module, args, kwargs, out):
                seen.append(i)
                x = _hidden(args, kwargs)
                y = out[0] if isinstance(out, tuple) else out
                if (
                    not torch.is_tensor(y)
                    or y.shape != x.shape
                    or y.shape[:2] != ids.shape
                ):
                    raise ValueError("Unsupported decoder output shape")
                if i in capture:
                    rows[i] = x[at].float().cpu().numpy()
                if (
                    plan
                    and plan.block == i
                    and plan.operation == "residual"
                    and plan.value != 1
                ):
                    where = at if plan.scope == "last" else mask
                    z = y.clone()
                    z[where] = torch.lerp(
                        x[where].float(), y[where].float(), plan.value
                    ).to(y.dtype)
                    y = z
                if start is not None and i >= start:
                    if not y.isfinite().all():
                        raise ValueError("Nonfinite hidden state")
                    if baseline is None:
                        states[i] = y.to("cpu", copy=True)
                    else:
                        ref = baseline.pop(i).to(y.device)
                        trace.append(
                            (
                                i,
                                int(((y != ref).any(-1) & mask).sum()),
                                float((y[at].float() - ref[at].float()).square().sum()),
                            )
                        )
                return (y, *out[1:]) if isinstance(out, tuple) else y

            return observe

        with ExitStack() as ctx:
            change = None
            if plan and plan.operation != "residual":
                layer = self.blocks[plan.block]
                target = layer.get_parameter(plan.tensor)
                if (
                    sum(
                        p is target
                        for _, p in self.model.named_parameters(remove_duplicate=False)
                    )
                    != 1
                ):
                    raise ValueError("Cannot isolate a shared parameter")
                change = ctx.enter_context(temporary_edit(layer, plan))
            for i, layer in enumerate(self.blocks):
                ctx.callback(
                    layer.register_forward_hook(hook(i), with_kwargs=True).remove
                )
            result = self.model(
                input_ids=ids,
                attention_mask=mask.long(),
                use_cache=False,
                return_dict=True,
            )
        if seen != list(range(self.depth)):
            raise ValueError("Decoder did not visit each block exactly once")
        scores = result.logits[at].float()
        if not scores.isfinite().all():
            raise ValueError("Nonfinite model scores")
        return scores, rows, states, trace, change

    @torch.inference_mode()
    def run(self, prompts, plan=None, *, capture=(), paired=False):
        logits, direct = [], []
        arrays = {i: [] for i in capture}
        reference = []
        totals = {}
        change = None
        seqs = [self.encode(p) for p in prompts]
        for offset in range(0, len(seqs), self.options.batch_size):
            batch = seqs[offset : offset + self.options.batch_size]
            start = plan.block if paired else None
            states = None
            if paired:
                base, _, states, _, _ = self._batch(batch, None, (), start=start)
                reference.extend(base[:, self.labels].tolist())
                del base
            scores, rows, _, trace, change = self._batch(
                batch, plan, capture, start=start, baseline=states
            )
            for i, count, d2 in trace:
                a, b = totals.get(i, (0, 0))
                totals[i] = a + count, b + d2
            logits.extend(scores[:, self.labels].tolist())
            direct.extend(
                self.tok.decode([i], skip_special_tokens=False)
                for i in scores.argmax(1).tolist()
            )
            for i in capture:
                arrays[i].append(torch.from_numpy(rows[i]))
        return {
            "logits": logits,
            "direct": direct,
            "captures": {i: torch.cat(v).numpy() for i, v in arrays.items()},
            "baseline": reference,
            "change": change,
            "trace": [
                {"block": i, "changed_tokens": n, "last_delta_l2": d**0.5}
                for i, (n, d) in totals.items()
            ],
        }


def evaluate_block(cp, output, plan, options):
    start = time.monotonic()
    runtime = Runtime(cp, options)
    rows = questions(plan.count)
    keys = [r["key"] for r in rows]
    result = runtime.run([r["prompt"] for r in rows], plan, paired=True)
    scores = {
        "baseline": grade(result["baseline"], keys),
        "edited": grade(result["logits"], keys),
    }
    from .confirm import paired

    trace = result["trace"]
    change = result["change"]
    if (plan.value == 1 if change is None else not change["changed"]) and (
        result["baseline"] != result["logits"]
        or any(t["changed_tokens"] for t in trace)
    ):
        raise ValueError("Identity replay disagrees with baseline")
    summary = {
        "backend": "transformers",
        "device": str(runtime.device),
        "dtype": str(runtime.model.dtype),
        "plan": plan.model_dump(exclude_none=True),
        "weight_edit": change,
        "decoder_blocks": runtime.depth,
        "replayed_blocks": [t["block"] for t in trace],
        "correct": {k: v["correct"] for k, v in scores.items()},
        **paired(scores["baseline"]["answers"], scores["edited"]["answers"], keys),
        "max_logit_delta": max(
            abs(x - y)
            for a, b in zip(result["baseline"], result["logits"], strict=True)
            for x, y in zip(a, b, strict=True)
        ),
        "seconds": time.monotonic() - start,
    }
    if Checkpoint(cp.root).identity != cp.identity:
        raise ValueError("Checkpoint changed during replay")
    report = {
        "schema": "weightlab.block_replay.v1",
        "checkpoint": cp.identity,
        "summary": summary,
        "trace": trace,
        "keys": keys,
        "scores": scores,
        "labels": runtime.labels,
        "sequences": [runtime.encode(r["prompt"]) for r in rows],
        "logits": {"baseline": result["baseline"], "edited": result["logits"]},
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(
        json.dumps(report, allow_nan=False, indent=2), encoding="utf-8"
    )
    return summary
