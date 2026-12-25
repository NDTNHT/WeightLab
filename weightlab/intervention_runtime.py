"""Shared fixed-shape forward path for greedy decoding and execution checks."""

from contextlib import ExitStack
from functools import partial

import torch

from .adapters import adapter
from .block_replay import temporary_edit
from .fingerprints import tensor_hash
from .fixed_experts import install_fixed_experts
from .generation_settings import resolve_generation
from .intervention_hooks import install
from .swift_settings import resolve


def location(position, text, ids, offsets):
    if position == "closing_parenthesis":
        char = text.rfind(")")
        matches = [i for i, (lo, hi) in enumerate(offsets) if lo <= char < hi]
        if len(matches) != 1:
            raise ValueError("Expected a closing parenthesis with one tokenizer offset")
        return matches[0]
    if position == "last":
        return len(ids) - 1
    if not -len(ids) <= position < len(ids):
        raise ValueError("Position outside prompt")
    return position % len(ids)


def orthogonal(rows):
    if rows is None:
        return None
    matrix = torch.tensor(rows, dtype=torch.float64).T
    if matrix.shape[1] > matrix.shape[0]:
        raise ValueError("Basis has more vectors than dimensions")
    lengths = matrix.norm(dim=0)
    if not lengths.isfinite().all() or (lengths == 0).any():
        raise ValueError("Expected nonzero basis vectors")
    q, r = torch.linalg.qr(matrix / lengths)
    if r.diag().abs().min() < 1e-8:
        raise ValueError("Dependent subspace vectors")
    return q


def transform(x, source, site, q, mode, seed, norm):
    a = x.detach().to("cpu", torch.float64)
    if mode == "identity":
        return x.clone()
    if mode == "random_norm":
        generator = torch.Generator().manual_seed(seed)
        delta = torch.randn(a.shape, generator=generator, dtype=a.dtype)
        delta *= norm / delta.norm()
    else:
        delta = -a if site.intervention == "suppress" else source.double() - a
        if q is not None:
            delta = q @ (q.T @ delta)
        if site.intervention == "interpolate":
            delta *= site.strength
    return (a + delta).to(x)


class Batch:
    """Hold clean site values for both directions, always indexed by original prompt positions."""

    def __init__(self, runtime, pairs, offset=0):
        self.runtime = runtime
        self.offset = offset
        self.positions = []
        self.values = {}
        self.norms = {}
        for pair in pairs:
            positions = []
            for s in runtime.sites:
                positions.append(
                    (
                        location(s.position, *pair[0]),
                        location(
                            s.donor_position
                            if s.donor_position is not None
                            else s.position,
                            *pair[1],
                        )
                        if pair[1]
                        else None,
                    )
                )
            if len(
                {
                    (s.block, s.component, positions[i][0], s.stream)
                    for i, s in enumerate(runtime.sites)
                }
            ) != len(positions):
                raise ValueError("Duplicate recipient intervention site")
            self.positions.append(positions)

    def begin(self, mode, step=0, active=None):
        self.mode = mode
        self.step = step
        self.active = range(len(self.positions)) if active is None else active
        self.edits = [[] for _ in self.positions]
        self.fired = set()

    def apply(self, block, component, tensor, token_index=None):
        donor = self.mode in ("donor", "reverse")
        result = tensor
        for i, s in enumerate(self.runtime.sites):
            if (block, component) != (s.block, s.component):
                continue
            for row in self.active:
                position = self.positions[row][i][int(donor)]
                if token_index is not None and position != token_index:
                    continue
                key = (row, i)
                if key in self.fired:
                    raise ValueError("Intervention visited twice")
                self.fired.add(key)
                selected = slice(None)
                if s.stream is not None:
                    streams = self.runtime.streams
                    width = tensor.shape[-1] // streams
                    if width * streams != tensor.shape[-1]:
                        raise ValueError("Unexpected residual width")
                    selected = slice(s.stream * width, (s.stream + 1) * width)
                index = (row, position if token_index is None else 0, selected)
                x = result[index]
                basis = self.runtime.bases[i]
                if basis is not None and basis.size(0) != x.numel():
                    raise ValueError(
                        "Subspace width disagrees with selected activation"
                    )
                if self.mode in ("baseline", "donor"):
                    if not self.step:
                        self.values[(self.mode, *key)] = x.to("cpu", copy=True)
                    continue
                source = self.values.get(("baseline" if donor else "donor", *key))
                seed = self.runtime.plan.seed + ((self.offset + row) * 32 + i) * 104729
                new = transform(
                    x, source, s, basis, self.mode, seed, self.norms.get(key)
                )
                if not new.isfinite().all():
                    raise ValueError("Nonfinite intervention")
                if not self.step:
                    magnitude = float((new.cpu().double() - x.cpu().double()).norm())
                    if self.mode == "edited":
                        self.norms[key] = magnitude
                    self.edits[row].append(
                        {
                            "block": block,
                            "component": component,
                            "stream": s.stream,
                            "position": position,
                            "delta_l2": magnitude,
                            "site": i,
                            "before_sha256": tensor_hash(x),
                            "after_sha256": tensor_hash(new),
                            "source_sha256": tensor_hash(source)
                            if source is not None
                            and s.intervention != "suppress"
                            and self.mode in ("edited", "reverse")
                            else None,
                        }
                    )
                if result is tensor:
                    result = tensor.clone()
                result[index] = new
        return result

    def verify(self):
        if len(self.fired) != len(self.active) * len(self.runtime.sites):
            raise ValueError("One or more requested activation sites did not execute")


class Decoder:
    def __init__(self, cp, plan, progress=None):
        self.progress = progress
        self.candidate = None
        self.cp = cp
        self.plan = plan
        self.backend, _, self.depth = adapter(cp)
        self.options = resolve(self.depth, self.backend)
        self.device = torch.device(self.options.device)
        self.sites = plan.sites()
        self.bases = [orthogonal(s.basis) for s in self.sites]
        self.components = {}
        for s in self.sites:
            self.components.setdefault(s.block, set()).add(s.component)
        self.weights = [w.replay() for w in plan.weights]
        if self.backend == "transformers":
            from .model_runtime import Runtime

            self.hf = Runtime(cp, self.options, require_labels=False)
            self.tok = self.hf.tok
            self.pad = self.hf.pad
            self.limit = self.hf.limit
            self.vocab = self.hf.vocab
            self.streams = 1
            config = self.hf.model.config
            for w in plan.all_weights():
                target = self.hf.blocks[w.block].get_parameter(w.tensor)
                if (
                    sum(
                        p is target
                        for _, p in self.hf.model.named_parameters(
                            remove_duplicate=False
                        )
                    )
                    != 1
                ):
                    raise ValueError("Cannot isolate a shared parameter")
        else:
            from .swift_prefill import LANG, m, setup

            self.options = self.options.model_copy(
                update={
                    "batch_size": getattr(
                        plan, "batch_size", max([2, *getattr(plan, "batch_sizes", [])])
                    )
                }
            )
            self.shards, config, self.tok = setup(cp, self.options)
            self.tok.no_padding()
            self.tok.no_truncation()
            self.config = config
            self.streams = config.hc_count
            self.vocab = config.vocab_size
            self.pad = config.pad_token_id
            self.limit = min(self.options.max_length, config.max_position_embeddings)
            self.rope = m.Qwen4MoeTextRotaryEmbedding(config).to(self.device)
            with torch.device("meta"):
                mixer = m.Qwen4MoeTextGatedResidual(config, use_combine=False)
            self.mixer = self.shards.fill(mixer, LANG + "hyper_connection_mixer.")
            self.head = self.shards.get("lm_head.weight")
        self.generation = resolve_generation(
            cp, plan, config, self.tok, self.vocab, self.pad
        )
        self.pad = self.generation.pad
        self.eos = self.generation.eos

    def encode(self, text):
        if self.backend == "transformers":
            enc = self.tok(
                text,
                add_special_tokens=False,
                return_offsets_mapping=self.tok.is_fast,
                truncation=False,
            )
            ids, offsets = enc["input_ids"], enc.get("offset_mapping", [])
        else:
            enc = self.tok.encode(text, add_special_tokens=False)
            ids, offsets = enc.ids, enc.offsets
        if not ids or min(ids) < 0 or max(ids) >= self.vocab or len(ids) > self.limit:
            raise ValueError("Empty, oversized or out-of-vocabulary input")
        return text, ids, offsets

    def set_width(self, need):
        self.width = self.plan.pad_to or self.options.pad_to or need
        if not need <= self.width <= self.limit:
            raise ValueError(
                f"Need {need} positions. Check pad_to and WEIGHTLAB_OPTIONS.max_length (limit {self.limit})"
            )

    def prepare(self, ctx, batch, i, layer, trace):
        if (rows := self.plan.expert_rows) is not None:
            install_fixed_experts(ctx, layer, rows)
        if self.progress:

            def notify(module, args):
                event = {
                    "mode": batch.mode,
                    "offset": batch.offset,
                    "token": batch.step + 1,
                    "tokens": getattr(self.plan, "steps", 1),
                    "block": i + 1,
                    "blocks": self.depth,
                    "batch_size": len(batch.positions),
                }
                if self.candidate:
                    event["candidate"] = self.candidate
                self.progress(event)

            ctx.callback(layer.register_forward_pre_hook(notify).remove)
        if batch.mode == "edited":
            for edit in self.weights:
                if i == edit.block:
                    change = ctx.enter_context(
                        temporary_edit(layer, edit, fingerprint=batch.step == 0)
                    )
                    if batch.step == 0:
                        for row in batch.edits:
                            row.append(
                                dict(
                                    block=i,
                                    tensor=edit.tensor,
                                    bounds=edit.bounds,
                                    **change,
                                )
                            )
        if i in self.components:
            install(
                ctx,
                layer,
                i,
                self.components[i],
                partial(batch.apply, i),
                len(batch.positions),
                self.width,
            )
        if trace is not None:

            def record(module, args, out):
                x = out[0] if isinstance(out, tuple) else out
                if i in trace or x.shape[:2] != (len(batch.positions), self.width):
                    raise ValueError("Unexpected decoder traversal or output")
                trace[i] = x.to("cpu", copy=True)

            ctx.callback(layer.register_forward_hook(record).remove)

    def forward(self, seqs, batch, trace=None, read_at=None):
        ids = torch.tensor([s + [self.pad] * (self.width - len(s)) for s in seqs])
        ends = torch.tensor([len(s) - 1 for s in seqs])
        at = torch.arange(len(seqs)), ends if read_at is None else torch.tensor(read_at)
        if self.backend == "transformers":
            mask = torch.arange(self.width)[None, :] <= ends[:, None]
            with ExitStack() as ctx:
                for i, layer in enumerate(self.hf.blocks):
                    self.prepare(ctx, batch, i, layer, trace)
                output = self.hf.model(
                    input_ids=ids.to(self.device),
                    attention_mask=mask.long().to(self.device),
                    use_cache=False,
                    return_dict=True,
                )
                scores = output.logits[at].float().cpu()
        else:
            h = self.shards.initial(ids)
            for i in range(self.depth):
                layer = self.shards.layer(self.config, i)
                with ExitStack() as ctx:
                    self.prepare(ctx, batch, i, layer, trace)
                    h, _, _ = self.shards.forward(layer, self.rope, h, ids, False)
                del layer
            x = self.mixer(h[at].to(self.device)).float()
            scores = torch.cat(
                [
                    torch.nn.functional.linear(x, w.to(self.device).float()).cpu()
                    for w in self.head.split(8192)
                ],
                dim=1,
            )
        batch.verify()
        if trace is not None and list(trace) != list(range(self.depth)):
            raise ValueError("Missing decoder trace")
        if scores.size(1) < 2 or not scores.isfinite().all():
            raise ValueError("Expected finite full vocabulary scores")
        return scores
