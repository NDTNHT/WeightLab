"""Paired prefix sharing and downstream replay for one Swift decoder intervention."""

import json
import time
from contextlib import contextmanager
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .checkpoint import Checkpoint, decoder_depth

SWIFT_ID = "c22f21a0ad67c6e1b71e910908eb8a630922c588c696f2c4bf6843d172f13b91"


def replay_catalog(cp, enabled, description):
    schema = ReplayPlan.model_json_schema()
    entry = {
        "description": description,
        "gpu": True,
        "enabled": False,
        "options": schema,
        "defaults": {
            k: v["default"]
            for k, v in schema["properties"].items()
            if "default" in v and v["default"] is not None
        },
    }
    try:
        depth = decoder_depth(getattr(cp, "config", {}), getattr(cp, "tensors", {}))
    except (TypeError, ValueError) as exc:
        entry["reason"] = str(exc)
        return entry
    schema["properties"]["block"]["maximum"] = depth - 1
    entry.update(decoder_blocks=depth, block_range=[0, depth - 1])
    if not enabled:
        entry["reason"] = "Requires --gpu-jobs"
    elif cp.identity != SWIFT_ID:
        entry["reason"] = "This CUDA adapter requires the reviewed Swift checkpoint"
    else:
        entry.update(
            enabled=True,
            example={"block": depth // 2, "operation": "residual", "value": 0.9},
        )
    return entry


def check_block(block, depth):
    if type(depth) is not int or depth < 1 or not 0 <= block < depth:
        raise ValueError(f"Expected a decoder block in [0, {depth})")


class ReplayPlan(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    block: int = Field(ge=0)
    operation: Literal["scale", "add", "set", "residual"] = "scale"
    value: float = Field(ge=-4, le=4)
    tensor: str | None = Field(
        default=None,
        max_length=160,
        pattern=r"^[A-Za-z][A-Za-z0-9_]*([.][A-Za-z0-9_]+)*$",
    )
    bounds: list[list[int]] | None = Field(default=None, min_length=1, max_length=3)
    scope: Literal["all", "last"] = "all"
    count: int = Field(default=32, ge=1, le=32)

    @model_validator(mode="after")
    def validate_request(self):
        if self.operation == "residual":
            if self.tensor is not None or self.bounds is not None:
                raise ValueError("Residual edits do not select weights")
        elif not self.tensor or self.scope != "all":
            raise ValueError(
                "Parameter edits require a block-relative tensor and scope=all"
            )
        for pair in self.bounds or []:
            if len(pair) != 2 or not 0 <= pair[0] < pair[1] <= 2**31 - 1:
                raise ValueError("Expected nonempty half-open intervals")
        return self

    def selection(self, shape):
        ranges = self.bounds or [[0, n] for n in shape]
        if not 1 <= len(shape) <= 3 or len(ranges) != len(shape):
            raise ValueError("Expected one interval per tensor axis")
        size = 1
        for (lo, hi), dim in zip(ranges, shape, strict=True):
            if hi > dim:
                raise ValueError("Selection exceeds tensor bounds")
            size *= hi - lo
        if size > 8_388_608:
            raise ValueError("Select at most 8,388,608 values with bounds")
        return tuple(slice(lo, hi) for lo, hi in ranges)

    def preflight(self, cp):
        if cp.identity != SWIFT_ID:
            raise ValueError("Block replay requires the reviewed Swift checkpoint")
        depth = decoder_depth(cp.config, cp.tensors)
        check_block(self.block, depth)
        if self.tensor:
            name = f"model.language_model.layers.{self.block}.{self.tensor}"
            data = cp.tensors.get(name)
            if data is None or data.dtype != "BF16" or "ngram_embedding.shard_" in name:
                raise ValueError("Select a resident BF16 parameter from this block")
            self.selection(data.shape)
        return depth


@contextmanager
def temporary_edit(layer, plan):
    """Restore the original values even if the edited forward raises."""
    import torch

    param = dict(layer.named_parameters()).get(plan.tensor)
    if param is None or not param.is_floating_point():
        raise ValueError("Unknown or non-floating parameter")
    with torch.no_grad():
        part = param[plan.selection(param.shape)]
        saved = part.clone()
        # Explicit copy: float() alone may alias a floating-point backup.
        work = saved.to(dtype=torch.float32, copy=True)
        if plan.operation == "scale":
            work.mul_(plan.value)
        elif plan.operation == "add":
            work.add_(plan.value)
        elif plan.operation == "set":
            work.fill_(plan.value)
        else:
            raise ValueError("Invalid parameter operation")
        try:
            part.copy_(work)
            if not part.isfinite().all():
                raise ValueError("Nonfinite edited weights")
            yield {
                "selected": part.numel(),
                "changed": int((part != saved).sum()),
                "delta_l2": float((part.float() - saved.float()).norm()),
            }
        finally:
            part.copy_(saved)


def replay(plan, initial, load, step, ends, *, depth, progress=None):
    """Load once per block. Fork the input at the chosen block, never reuse suffix outputs."""
    import torch

    check_block(plan.block, depth)
    if (
        initial.ndim != 3
        or initial.size(0) != plan.count
        or ends.shape != (plan.count,)
        or (ends < 0).any()
        or (ends >= initial.size(1)).any()
    ):
        raise ValueError("Invalid hidden-state batch or token positions")
    at = torch.arange(plan.count), ends
    valid = torch.arange(initial.size(1))[None, :] <= ends[:, None]
    baseline = initial
    edited = None
    mutation = None
    trace = []
    for i in range(depth):
        layer = load(i)
        if i == plan.block:
            edited = baseline.clone()
        baseline = step(layer, baseline)
        if i == plan.block and plan.operation == "residual":
            where = at if plan.scope == "last" else valid
            if plan.value == 0:
                update = edited[where]
            elif plan.value == 1:
                update = baseline[where]
            else:
                update = torch.lerp(
                    edited[where].float(), baseline[where].float(), plan.value
                ).to(baseline.dtype)
            edited = baseline.clone()
            edited[where] = update
            del update
        elif i == plan.block:
            with temporary_edit(layer, plan) as mutation:
                edited = step(layer, edited)
        elif i > plan.block:
            edited = step(layer, edited)
        del layer
        if i >= plan.block:
            if edited.shape != baseline.shape or not edited.isfinite().all():
                raise ValueError("Invalid replay output")
            delta = edited[at].float() - baseline[at].float()
            trace.append(
                {
                    "block": i,
                    "changed_tokens": int(((edited != baseline).any(-1) & valid).sum()),
                    "last_delta_l2": float(delta.norm()),
                }
            )
        if progress is not None:
            progress(i)
    return baseline, edited, trace, mutation


def evaluate(root, output, **settings):
    """Run the Swift adapter on the same questions and answer head as the pilot."""
    plan = ReplayPlan.model_validate(settings)
    cp = Checkpoint(root)
    depth = plan.preflight(cp)
    if output.exists() or output.resolve().is_relative_to(cp.root):
        raise ValueError("Choose a fresh output outside the checkpoint")
    import torch

    from .contextual import grade
    from .swift_prefill import DEV, LANG, Shards, config, corpus, forward, m

    start = time.monotonic()
    torch.set_num_threads(4)
    with torch.inference_mode():
        shards = Shards(cp)
        c = config(root)
        if c.num_hidden_layers != depth:
            raise ValueError("Loaded model depth disagrees with checkpoint")
        rows, seqs, labels = corpus(root)
        seqs = seqs[: plan.count]
        if len(seqs) != plan.count or not all(0 < len(seq) <= 96 for seq in seqs):
            raise ValueError("Unexpected prompt dimensions")
        ids = torch.tensor([seq + [248044] * (96 - len(seq)) for seq in seqs])
        ends = torch.tensor([len(seq) - 1 for seq in seqs])
        at = torch.arange(plan.count), ends
        rope = m.Qwen4MoeTextRotaryEmbedding(c).to(DEV)
        head = shards.head(c, labels)
        initial = shards.get(LANG + "embed_tokens.weight")[ids].repeat(1, 1, 4)
        before, after, trace, mutation = replay(
            plan,
            initial,
            lambda i: shards.layer(c, i),
            lambda layer, x: forward(layer, rope, x, ids, False)[0],
            ends,
            depth=depth,
            progress=lambda i: print(
                f"Block {i + 1}/{depth}: " + ("shared" if i < plan.block else "paired"),
                flush=True,
            ),
        )
        keys = [row["key"] for row in rows[: plan.count]]
        logits = [head(x[at].to(DEV)).float().cpu() for x in (before, after)]
        if not all(z.isfinite().all() for z in logits):
            raise ValueError("Nonfinite scores")
        sham = plan.value == 1 if mutation is None else not mutation["changed"]
        if sham and (
            not torch.equal(*logits) or any(row["changed_tokens"] for row in trace)
        ):
            raise ValueError("Identity replay disagrees with the baseline")
        scores = {
            name: grade(z.tolist(), keys)
            for name, z in zip(("baseline", "edited"), logits, strict=True)
        }
        left, right = [z.argmax(1) for z in logits]
        expected = torch.tensor(keys)
        summary = {
            "plan": plan.model_dump(exclude_none=True),
            "weight_edit": mutation,
            "decoder_blocks": depth,
            "replayed_blocks": [entry["block"] for entry in trace],
            "correct": {k: v["correct"] for k, v in scores.items()},
            "changes": int((left != right).sum()),
            "repairs": int(((left != expected) & (right == expected)).sum()),
            "losses": int(((left == expected) & (right != expected)).sum()),
            "max_logit_delta": float((logits[1] - logits[0]).abs().max()),
            "seconds": time.monotonic() - start,
            "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        }
    if Checkpoint(root).identity != cp.identity:
        raise ValueError("Checkpoint changed")
    report = {
        "schema": "weightlab.block_replay.v1",
        "checkpoint": cp.identity,
        "summary": summary,
        "trace": trace,
        "labels": labels,
        "keys": keys,
        "scores": scores,
        "sequences": seqs,
        "logits": {"baseline": logits[0].tolist(), "edited": logits[1].tolist()},
    }
    text = json.dumps(report, allow_nan=False, indent=2)
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(text, encoding="utf-8")
    return summary
