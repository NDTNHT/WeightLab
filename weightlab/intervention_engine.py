"""Execute one reproducible intervention plan in an isolated inference worker."""

import json
import os
from contextlib import contextmanager

import torch

from .checkpoint import Checkpoint
from .fingerprints import describe, digest
from .intervention_plan import InvariancePlan, PatchPlan, Site
from .intervention_runtime import Batch, Decoder


@contextmanager
def deterministic(seed):
    previous = torch.are_deterministic_algorithms_enabled()
    warnings = torch.is_deterministic_algorithms_warn_only_enabled()
    old = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        with (
            torch.random.fork_rng(devices=[]),
            torch.backends.cudnn.flags(benchmark=False, deterministic=True),
        ):
            torch.random.default_generator.manual_seed(seed)
            torch.use_deterministic_algorithms(True)
            yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warnings)
        if old is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)


def greedy(dec, batch, prompts, mode):
    seqs = [p[1].copy() for p in prompts]
    runs = [
        {"token_ids": [], "margins": [], "finish_reason": "length", "edits": []}
        for _ in prompts
    ]
    for step in range(dec.plan.steps):
        batch.begin(mode, step)
        scores = dec.generation.mask(dec.forward(seqs, batch), step)
        best = scores.argmax(1, keepdim=True)
        maxima = scores.gather(1, best)
        second = scores.scatter(1, best, -torch.inf).amax(1, keepdim=True)
        gaps = (maxima.double() - second.double()).flatten().tolist()
        for row, (run, seq, token) in enumerate(
            zip(runs, seqs, best.flatten().tolist(), strict=True)
        ):
            if step == 0:
                run["edits"] = sorted(batch.edits[row], key=lambda e: e["block"])
            if run["finish_reason"] != "length":
                continue
            run["token_ids"].append(token)
            run["margins"].append(gaps[row] if second[row].isfinite().item() else None)
            seq.append(token)
            if token in dec.eos or token in dec.generation.stop:
                run["finish_reason"] = "eos" if token in dec.eos else "stop"
                run["stop_id"] = token
        if all(r["finish_reason"] != "length" for r in runs):
            break
    for run in runs:
        ids = run["token_ids"]
        if run["finish_reason"] == "stop":
            ids = ids[:-1]
        run["text"] = dec.tok.decode(
            ids, skip_special_tokens=dec.plan.skip_special_tokens
        )
    return runs


def generate(dec):
    plan = dec.plan
    pairs = [
        (dec.encode(e.prompt), dec.encode(e.donor) if e.donor else None)
        for e in plan.examples()
    ]
    dec.set_width(max(len(p[1]) for pair in pairs for p in pair if p) + plan.steps - 1)
    dec.metadata = describe(dec)
    key = digest([dec.metadata["execution_fingerprint"], [p[0][1] for p in pairs]])
    if plan.expected_baseline_fingerprint and plan.expected_baseline_fingerprint != key:
        raise ValueError(
            "Incompatible baseline fingerprint: check execution settings, checkpoint and ordered prompts"
        )
    dec.metadata["baseline_fingerprint"] = key
    candidates = getattr(plan, "candidates", [])
    stats = {c.name: {"changed_rows": 0, "changed_first_tokens": 0} for c in candidates}
    if candidates:
        dec.metadata["candidate_metrics"] = stats
    patch = isinstance(plan, PatchPlan)
    need_source = patch or any(s.intervention != "suppress" for s in dec.sites)
    for offset in range(0, len(pairs), plan.batch_size):
        group = pairs[offset : offset + plan.batch_size]
        valid = len(group)
        group += group[-1:] * (plan.batch_size - valid)
        batch = Batch(dec, group, offset)
        recipients, donors = zip(*group)
        results = {"baseline": greedy(dec, batch, recipients, "baseline")}
        if need_source:
            results["donor"] = greedy(dec, batch, donors, "donor")
        if dec.sites or dec.weights:
            results["edited"] = greedy(dec, batch, recipients, "edited")
        for candidate in candidates:
            dec.candidate = candidate.name
            dec.weights = [edit.replay() for edit in candidate.weights]
            try:
                results["candidate:" + candidate.name] = greedy(
                    dec, batch, recipients, "edited"
                )
            finally:
                dec.weights = []
                dec.candidate = None
        if patch:
            for mode in plan.controls:
                results[mode] = greedy(
                    dec, batch, donors if mode == "reverse" else recipients, mode
                )
        for i in range(valid):
            runs = {k: r[i] for k, r in results.items()}
            result = {"index": offset + i, "input_ids": recipients[i][1], "runs": runs}
            for candidate in candidates:
                run = runs["candidate:" + candidate.name]
                base = runs["baseline"]["token_ids"]
                ids = run["token_ids"]
                run["first_changed_token"] = next(
                    (j for j, (a, b) in enumerate(zip(base, ids)) if a != b),
                    min(len(ids), len(base)) if len(ids) != len(base) else None,
                )
                stats[candidate.name]["changed_rows"] += int(ids != base)
                stats[candidate.name]["changed_first_tokens"] += int(ids[0] != base[0])
            if need_source:
                result["donor_ids"] = donors[i][1]
            if "identity" in runs:
                result["identity_equal"] = all(
                    runs["baseline"][k] == runs["identity"][k]
                    for k in ("token_ids", "margins")
                )
            yield result


def compare(ref, other, row, other_row, length, plan):
    left, a = ref
    right, b = other

    def difference(x, y):
        if not x.isfinite().all() or not y.isfinite().all():
            raise ValueError("Nonfinite invariance trace")
        d = (x.double() - y.double()).abs()
        return float(d.max()), bool(
            (d > plan.atol + plan.rtol * x.double().abs()).any()
        )

    first = None
    peak = 0.0
    for i in left:
        change, failed = difference(left[i][row, :length], right[i][other_row, :length])
        peak = max(peak, change)
        if first is None and failed:
            first = i
    logits, failed = difference(a[row], b[other_row])
    return {
        "passed": first is None and not failed,
        "first_divergent_block": first,
        "max_hidden_delta": peak,
        "max_logit_delta": logits,
        "greedy_equal": bool(a[row].argmax() == b[other_row].argmax()),
    }


def invariance(dec):
    plan = dec.plan
    primary = dec.encode(plan.prompt)
    neighbor = dec.encode(plan.neighbor)
    suffix = dec.encode(plan.suffix)
    donor = dec.encode(plan.donor) if plan.donor else None
    n = len(primary[1])
    m = len(neighbor[1])
    if primary[1] == neighbor[1]:
        raise ValueError("Choose a neighboring prompt with different token IDs")
    dec.set_width(max(n + len(suffix[1]), m, len(donor[1]) if donor else 0))
    dec.metadata = describe(dec)
    pair = (primary, donor)
    batch = Batch(dec, [pair, pair])

    def run(a, b, mode="baseline", active=(), ends=None):
        batch.begin(mode, active=active)
        trace = {}
        scores = dec.forward([a, b], batch, trace, ends)
        return trace, scores

    a, b = primary[1], neighbor[1]
    ref = run(a, b, active=[0])
    checks = {}
    single = Batch(dec, [pair])
    single.begin("baseline", active=[])
    trace = {}
    one = trace, dec.forward([a], single, trace)
    for size in plan.batch_sizes:
        if size == 1:
            continue
        if size == 2:
            other = ref
        else:
            physical = Batch(dec, [pair] * size)
            physical.begin("baseline", active=[])
            trace = {}
            other = trace, dec.forward([a] + [b] * (size - 1), physical, trace)
        checks[f"batch_size_1_vs_{size}"] = compare(one, other, 0, 0, n, plan)
        del other
    del one, trace
    checks["batch_order"] = compare(ref, run(b, a), 0, 1, n, plan)
    checks["neighbor"] = compare(ref, run(a, a), 0, 0, n, plan)
    checks["suffix"] = compare(
        ref, run(a + suffix[1], b, ends=[n - 1, m - 1]), 0, 0, n, plan
    )
    checks["identity"] = compare(ref, run(a, b, "identity", [0]), 0, 0, n, plan)
    if donor:
        run(donor[1], b, "donor", [0])
    edited = run(a, b, "edited", [0])
    checks["isolation"] = compare(ref, edited, 1, 1, m, plan)
    effect = compare(ref, edited, 0, 0, n, plan)
    del edited
    edits = batch.edits[0]
    checks["restoration"] = compare(ref, run(a, b), 0, 0, n, plan)
    changed = any(e["delta_l2"] > 0 for e in edits)
    return {
        "index": 0,
        "checks": checks,
        "passed": changed and all(c["passed"] for c in checks.values()),
        "intervention_effect": effect,
        "nonzero_intervention": changed,
        "edits": edits,
        "input_ids": a,
        "neighbor_ids": b,
        "suffix_ids": suffix[1],
    }


@torch.inference_mode()
def evaluate(cp, output, kind, plan, emit, progress=None):
    if plan.operation != kind:
        raise ValueError("Operation disagrees with job kind")
    plan.preflight(cp)
    if output.exists() or output.resolve().is_relative_to(cp.root):
        raise ValueError("Choose fresh output outside the checkpoint")
    test = isinstance(plan, InvariancePlan)
    if test and not plan.sites():
        plan = plan.model_copy(
            update={"interventions": [Site(block=0, intervention="suppress")]}
        )
    with deterministic(plan.seed):
        dec = Decoder(cp, plan, progress)
        rows = [invariance(dec)] if test else generate(dec)
        count = decisions = identities = failures = 0
        if plan.persistent:
            output.mkdir(parents=True, exist_ok=False, mode=0o700)
        for row in rows:
            count += 1
            decisions += sum(
                len(run["token_ids"]) for run in row.get("runs", {}).values()
            )
            if "identity_equal" in row:
                identities += 1
                failures += int(not row["identity_equal"])
            if plan.persistent:
                with (output / "answers.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            emit(row)
        if Checkpoint(cp.root).identity != cp.identity:
            raise ValueError("Checkpoint changed during intervention")
        summary = {
            **dec.metadata,
            "backend": dec.backend,
            "device": str(dec.device),
            "checkpoint": cp.identity,
            "count": count,
            "decisions": decisions,
            "seed": plan.seed,
            "width": dec.width,
            "batch_size": 2 if test else plan.batch_size,
            "persistent": plan.persistent,
            "identity_checks": identities,
            "identity_failures": failures,
        }
        if test:
            summary["passed"] = rows[0]["passed"]
        if plan.persistent:
            (output / "report.json").write_text(
                json.dumps(
                    {"summary": summary, "plan": plan.model_dump()}, allow_nan=False
                ),
                encoding="utf-8",
            )
        return summary
