"""Local stdio MCP server. Every input belongs to a single call."""

import argparse
import hashlib
import inspect
import json
from contextlib import asynccontextmanager
from functools import wraps
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import TextContent, ToolAnnotations
from pydantic import Field, ValidationError

from . import (
    behavior,
    causal,
    comparison,
    controls,
    decisions,
    manifests,
    mathops,
    randomized,
    semantic,
    streaming,
    tracing,
)
from .block_replay import ReplayPlan
from .checkpoint import Checkpoint
from .experiments import Edit, Lab, Limits, Matrix, digest
from .intervention_plan import GenerationPlan, InvariancePlan, PatchPlan
from .jobs import Jobs
from .precision import Decode, Positive, Precision
from .storage import Region, Selection, compare_storage

Batch = list[list[float]] | Matrix
Source = Literal["base", "reference"]
READ = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
SAVE = ToolAnnotations(
    readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False
)


def _provenance(checkpoint, selector, values, *, raw=False, lab=None):
    tensor = checkpoint.tensors[selector.name]
    result = {
        "checkpoint": checkpoint.identity,
        "selector": selector.model_dump(mode="json", exclude_none=True),
        "file": tensor.file,
        "stored_dtype": tensor.dtype,
        "representation": "stored" if raw else "decoded",
        "values_sha256": hashlib.sha256(
            np.ascontiguousarray(values).view(np.uint8)
        ).hexdigest(),
    }
    if not raw:
        if selector.patch:
            report = lab.record(selector.patch)[1]["report"]
            result["representation"] = (
                report.get("precision", "fp32").upper() + " overlay"
            )
            result["encoding"] = {
                k: report[k]
                for k in ("precision", "scale", "zero_point")
                if k in report
            }
        result["decoded_dtype"] = str(values.dtype)
        if selector.decode is None and tensor.dtype in {"F8_E4M3", "F8_E5M2"}:
            result.update(
                scale=selector.name + "_scale_inv", weight_block_size=checkpoint.block
            )
    return result


class Target(Lab):
    """Call-local metadata and selectors. No loaded model survives an analysis call."""

    def __init__(self, target_path, db, reference_path=None, captures_path=None):
        def load(path):
            if not path.strip():
                raise ValueError("Expected a nonempty local checkpoint path")
            return Checkpoint(Path(path).expanduser())

        base = load(target_path)
        reference = load(reference_path) if reference_path is not None else None
        self.captures = load(captures_path) if captures_path is not None else None
        super().__init__(base, db, reference)

    def protect(self, output):
        if output.resolve() != output or any(
            output.is_relative_to(cp.path)
            for cp in (*self.models.values(), self.captures)
            if cp is not None
        ):
            raise ValueError("Store records and jobs outside the input paths")

    def save(self, kind, body):
        self.protect(self.db)
        return super().save(kind, body)

    def model(self, source):
        cp = self.models[source]
        if cp is None:
            raise ValueError("Supply reference_path for a reference checkpoint")
        return cp

    def batch(self, value):
        if isinstance(value, Matrix):
            if self.captures is None or value.patch or value.source != "base":
                raise ValueError(
                    "Supply captures_path and an unpatched capture selector"
                )
            return self.captures.read(
                value.name,
                expert=value.expert,
                decode=value.decode,
                rows=list(value.rows) if value.rows else None,
                cols=list(value.cols) if value.cols else None,
            )
        return value

    def provenance(self, cp, m, a, **kwargs):
        return _provenance(cp, m, a, lab=self, **kwargs)

    def measure(self, matrix, operation, **options):
        values = self.read(matrix)
        return {
            **operation(values, **options),
            **self.provenance(self.model(matrix.source), matrix, values),
            "computation_dtype": "float64",
        }


def _unsupported(exc):
    """Convert validation and capability failures to an actionable MCP result."""
    while exc.__cause__ is not None and not isinstance(exc, ValidationError):
        exc = exc.__cause__
    if isinstance(exc, ValidationError):
        missing = [
            f"{'.'.join(map(str, issue['loc']))}: {issue['msg']}"
            for issue in exc.errors(include_input=False)[:8]
        ]
        reason = "Check the required arguments for this tool"
    elif isinstance(exc, KeyError):
        reason = f"Missing tensor or field: {exc}"
        missing = [str(exc)]
    else:
        reason = (str(exc).strip() or type(exc).__name__)[:400]
        missing = [reason]
    return {
        "supported": False,
        "unsupported_reason": reason,
        "missing_requirements": missing,
    }


class WeightLab(FastMCP):
    """Also handle input validation failures raised before an execution tool runs."""

    async def call_tool(self, name, arguments):
        try:
            return await super().call_tool(name, arguments)
        except ToolError as exc:
            if name not in self.execution_tools:
                raise
            result = _unsupported(exc)
            return [TextContent(type="text", text=json.dumps(result))], result


def build(*, db=None, jobs_dir=None):
    home = Path.home() / ".weightlab"
    db = Path(db or home / "experiments.sqlite3").resolve()
    jobs = Jobs(Path(jobs_dir or home / "jobs").resolve())

    @asynccontextmanager
    async def lifespan(_server):
        try:
            yield {}
        finally:
            jobs.close()

    server = WeightLab(
        "weightlab",
        lifespan=lifespan,
        instructions=(
            "Pass target_path on each weight operation, using a local SafeTensors directory "
            "or an isolated .safetensors file. There is no active target. "
            "Use reference_path for comparisons and captures_path for saved observations. "
            "Start with checkpoint_summary and tensor_inventory. Bounds are zero-based half-open. "
            "Inspect job_catalog for this target before running experiments. "
            "Persist records and reversible patch overlays only when requested."
        ),
    )
    server.execution_tools = set()

    def targeted(annotations, *, execution=False, inline=False):
        """Publish a shared path schema while passing a fresh Target to each handler."""

        def register(fn):
            signature = inspect.signature(fn)
            params = list(signature.parameters.values())
            if not inline:
                params.pop(0)
            path = inspect.Parameter
            params.append(
                path(
                    "target_path",
                    path.KEYWORD_ONLY,
                    annotation=str | None if inline else str,
                    default=None if inline else path.empty,
                )
            )
            if not inline:
                for key in ("reference_path", "captures_path"):
                    params.append(
                        path(
                            key, path.KEYWORD_ONLY, annotation=str | None, default=None
                        )
                    )

            @wraps(fn)
            def dispatch(
                *, target_path=None, reference_path=None, captures_path=None, **kwargs
            ):
                if inline and target_path is None:
                    return fn(**kwargs)
                lab = Target(target_path, db, reference_path, captures_path)
                if inline:
                    return fn(**kwargs)
                return fn(lab, **kwargs)

            dispatch.__signature__ = signature.replace(parameters=params)
            if execution:
                server.execution_tools.add(fn.__name__)
            server.add_tool(dispatch, annotations=annotations)
            return fn

        return register

    @targeted(READ)
    def checkpoint_digest(lab, source: Source = "base") -> dict[str, object]:
        """Stream all configured file bytes for a content fingerprint. Expensive. Use only for full checkpoint identity checks."""
        return {**lab.model(source).content_digest(), "source": source}

    @targeted(READ)
    def tensor_statistics(
        lab,
        name: str,
        source: Source = "base",
        bins: int = 32,
        percentiles: list[float] | None = None,
        raw: bool = False,
        decode: Decode | None = None,
    ) -> dict[str, object]:
        """Stream a whole tensor, including large tensors. Return moments, histogram and percentiles. Use raw for unscaled storage."""
        cp = lab.model(source)
        return {
            **streaming.tensor_statistics(
                cp, name, bins=bins, percentiles=percentiles, raw=raw, decode=decode
            ),
            "checkpoint": cp.identity,
            "source": source,
        }

    @targeted(READ)
    def compare_layers(
        lab, query: str = "", offset: int = 0, limit: int = 25, by_layer: bool = False
    ) -> dict[str, object]:
        """Screen decoded differences against reference_path. Default pages by tensor. by_layer=true scans all matching tensors of each selected layer and returns aggregates plus exclusion examples. Check alignment separately."""
        ref = lab.model("reference")
        return {
            **comparison.compare_layers(
                lab.model("base"),
                ref,
                query=query,
                offset=offset,
                limit=limit,
                by_layer=by_layer,
            ),
            "base_identity": lab.identity,
            "reference_identity": ref.identity,
        }

    @targeted(READ)
    def quantization_error(
        lab,
        name: str,
        reference_name: str | None = None,
        expert: int | None = None,
        block_size: list[int] | None = None,
        top: int = 10,
        decode: Decode | None = None,
        reference_decode: Decode | None = None,
    ) -> dict[str, object]:
        """Measure decoded base error per block against an aligned matrix from reference_path. Check that quantization is the only change before attributing drift."""
        ref = lab.model("reference")
        return {
            **comparison.quantization_error(
                lab.model("base"),
                ref,
                name,
                reference_name=reference_name,
                expert=expert,
                block_size=block_size,
                top=top,
                decode=decode,
                reference_decode=reference_decode,
            ),
            "base_identity": lab.identity,
            "reference_identity": ref.identity,
        }

    @targeted(READ)
    def randomized_spectrum(
        lab,
        name: str,
        source: Source = "base",
        expert: int | None = None,
        k: int = 10,
        seed: int = 0,
        oversampling: int = 8,
        iterations: int = 2,
        decode: Decode | None = None,
    ) -> dict[str, object]:
        """Estimate leading singular values of a whole matrix by seeded streaming randomized SVD. Does not determine full rank."""
        cp = lab.model(source)
        return {
            **randomized.randomized_spectrum(
                cp,
                name,
                expert=expert,
                k=k,
                seed=seed,
                oversampling=oversampling,
                iterations=iterations,
                decode=decode,
            ),
            "checkpoint": cp.identity,
            "source": source,
        }

    @targeted(READ)
    def checkpoint_summary(lab, source: Source = "base") -> dict[str, object]:
        """Inspect checkpoint configuration and header totals, including auxiliary tensors."""
        return {
            **lab.model(source).summary(),
            "capabilities": {
                kind: {
                    key: value
                    for key, value in entry.items()
                    if key
                    in {
                        "supported",
                        "backend",
                        "missing_requirements",
                        "unsupported_reason",
                        "required",
                    }
                }
                for kind, entry in jobs.catalog(lab.model(source))[
                    "experiments"
                ].items()
            },
            "captures": lab.captures.summary() if lab.captures else None,
        }

    @targeted(READ)
    def tensor_inventory(
        lab,
        query: str = "",
        offset: int = 0,
        limit: int = 25,
        source: Literal["base", "reference", "captures"] = "base",
    ) -> dict[str, object]:
        """Page through names, inferred roles, dtypes, shapes and shard locations. Filter by substring."""
        cp = lab.captures if source == "captures" else lab.model(source)
        if cp is None:
            raise ValueError("Supply captures_path")
        return cp.inventory(query, offset, limit)

    @targeted(READ)
    def inspect_region(
        lab,
        region: Region,
        offset: Annotated[int, Field(ge=0)] = 0,
        count: Annotated[int, Field(ge=1, le=64)] = 8,
    ) -> dict[str, object]:
        """Inspect stored values, bytes, absolute coordinates, finite extrema and counts. Supply one [start, stop] per axis or omit bounds for a small tensor. Offset pages the row-major preview."""
        return Selection(lab.model(region.source), region).report(offset, count)

    @targeted(READ)
    def compare_tensor_storage(
        lab, left: Region, right: Region, limit: Annotated[int, Field(ge=1, le=32)] = 8
    ) -> dict[str, object]:
        """Compare equal-shape and equal-dtype regions byte for byte. Includes signed zero and NaN payload differences. FP8 scales are separate tensors."""
        return compare_storage(
            Selection(lab.model(left.source), left),
            Selection(lab.model(right.source), right),
            limit,
        )

    @targeted(READ)
    def tensor_preview(
        lab,
        matrix: Matrix,
        raw: bool = False,
        count: Annotated[int, Field(ge=1, le=64)] = 16,
    ) -> dict[str, object]:
        """Preview at most 64 row-major values. Raw returns unscaled numbers and exact byte hex."""
        a = lab.read(matrix, raw)
        v = a.reshape(-1)[:count]
        return {
            **lab.provenance(lab.model(matrix.source), matrix, a, raw=raw),
            "shape": list(a.shape),
            "dtype": str(a.dtype),
            "raw": raw,
            "values": [
                str(x)
                if (isinstance(x, int) and abs(x) >= 2**53) or not np.isfinite(x)
                else x
                for x in (
                    v.tolist() if a.dtype.kind in "iub" else v.astype(float).tolist()
                )
            ],
            "hex_bytes": v.tobytes().hex() if raw else None,
            "truncated": a.size > count,
        }

    @targeted(READ)
    def matrix_stats(lab, matrix: Matrix) -> dict[str, object]:
        """Summarize a decoded vector or matrix. Coordinate indices are relative to the selected slice."""
        return lab.measure(matrix, mathops.stats)

    @targeted(READ)
    def matrix_spectrum(lab, matrix: Matrix, k: int = 10) -> dict[str, object]:
        """Compute thin SVD, squared energy, effective rank and up to 64 leading values."""
        return lab.measure(matrix, mathops.spectrum, k=k)

    @targeted(READ)
    def compare_matrices(
        lab,
        reference: Matrix,
        candidate: Matrix,
        k: int = 10,
        inputs: Batch | None = None,
    ) -> dict[str, object]:
        """Measure candidate error against reference and optional output drift on shared input rows or a capture."""
        a, b = lab.read(reference), lab.read(candidate)
        return {
            **mathops.compare(a, b, k, lab.batch(inputs)),
            "alignment": comparison.alignment_diagnostics(a, b),
            "reference": lab.provenance(lab.model(reference.source), reference, a),
            "candidate": lab.provenance(lab.model(candidate.source), candidate, b),
            "computation_dtype": "float64",
        }

    def require_moe(lab):
        from .limits import MAX_EXPERTS

        cp = lab.model("base")
        if not any(
            len(t.shape) == 2
            and 1 < t.shape[0] <= MAX_EXPERTS
            and name.endswith(
                (
                    ".mlp.gate.weight",
                    ".block_sparse_moe.gate.weight",
                    ".mlp.router.weight",
                )
            )
            or ".experts." in name
            and len(t.shape) in (2, 3)
            for name, t in cp.tensors.items()
        ):
            raise ValueError("Missing MoE router or expert weights")

    def routing_summary(
        lab,
        probabilities: behavior.Matrix,
        k: behavior.Top | None = None,
        reference: behavior.Matrix | None = None,
        top: behavior.Top = 8,
    ) -> dict[str, object]:
        """Analyze full router probabilities. Omit k to use the checkpoint's routing fan-out."""
        from .expert_scan import routing_top_k
        from .limits import MAX_EXPERTS

        require_moe(lab)
        if len(probabilities[0]) > MAX_EXPERTS:
            raise ValueError(f"At most {MAX_EXPERTS} experts")
        return behavior.routing_summary(
            probabilities,
            k=routing_top_k(lab.model("base"), k),
            reference=reference,
            top=top,
        )

    @targeted(READ, execution=True)
    def expert_replay(
        lab,
        gate: Matrix,
        up: Matrix,
        down: Matrix,
        inputs: Batch,
        neuron: int | None = None,
        factor: float | None = None,
        other_inputs: Batch | None = None,
    ) -> dict[str, object]:
        """Replay a bias-free SwiGLU expert on rows or named captures. Optionally patch an aligned donor neuron, then scale."""
        if neuron is not None and factor is None:
            raise ValueError("Supply factor for a neuron intervention")
        if any(
            isinstance(v, Matrix) and v.name.startswith("block_input.")
            for v in (inputs, other_inputs)
        ):
            raise ValueError(
                "Expert replay requires expert inputs, not decoder block inputs"
            )
        require_moe(lab)
        selectors = {"gate": gate, "up": up, "down": down}
        weights = {key: lab.read(m) for key, m in selectors.items()}
        return {
            **mathops.replay(
                **weights,
                inputs=lab.batch(inputs),
                neuron=neuron,
                factor=1.0 if factor is None else factor,
                other_inputs=lab.batch(other_inputs),
            ),
            "matrices": {
                key: lab.provenance(lab.model(m.source), m, weights[key])
                for key, m in selectors.items()
            },
            "computation_dtype": "float64",
        }

    @targeted(READ, execution=True)
    def analyze_capture(
        lab,
        analysis: Literal["activation", "routing", "contrast"],
        observed: Matrix,
        reference: Matrix | None = None,
        k: int | None = None,
        groups: behavior.Groups | None = None,
        trials: behavior.Trials = 1,
    ) -> dict[str, object]:
        """Analyze named captures. Contrast subtracts paired reference rows, optionally grouping tokens by prompt ID and correcting across planned trials. Routing requires full probabilities."""
        if analysis != "contrast" and (groups is not None or trials != 1):
            raise ValueError("groups and trials apply to contrast only")
        if analysis == "routing" and any(
            m and m.name.startswith("block_input.") for m in (observed, reference)
        ):
            raise ValueError("Routing requires pre-selection router probabilities")
        x, y = lab.batch(observed), lab.batch(reference)
        if x.size > 262144 or (y is not None and y.size > 262144):
            raise ValueError("select at most 262144 entries per capture")
        a, b = x.tolist(), None if y is None else y.tolist()
        if analysis == "routing":
            report = routing_summary(lab, a, k, b)
        elif analysis == "contrast":
            if b is None:
                raise ValueError("supply matched reference observations")
            report = behavior.activation_contrast(a, b, groups=groups, trials=trials)
        else:
            report = behavior.activation_summary(a, reference=b)
        report["capture_checkpoint"] = lab.captures.identity
        report["observed"] = lab.provenance(lab.captures, observed, x)
        if reference is not None:
            report["reference"] = lab.provenance(lab.captures, reference, y)
        report["computation_dtype"] = "float64"
        return report

    @targeted(SAVE)
    def propose_patch(
        lab,
        matrix: Matrix,
        edit: Edit,
        hypothesis: Annotated[str, Field(min_length=1, max_length=2048)],
        limits: Limits | None = None,
        persist: bool = False,
        precision: Precision | None = None,
        scale: Positive | None = None,
        zero_point: Annotated[int, Field(strict=True)] = 0,
    ) -> dict[str, object]:
        """Preview an overlay. Explicit precision rounds only edited coordinates. FP8 and integer scale defaults to automatic. Use matrix.decode for integer input scales. Preview returns patch=null and writes nothing. Only persist on request. Use index for row/column/singular, index and column for weight, left and right for rank_one. Indices are slice-relative."""
        return lab.propose(
            matrix,
            edit,
            hypothesis,
            limits or Limits(),
            persist,
            precision,
            scale,
            zero_point,
        )

    @targeted(READ)
    def verify_patch(lab, patch: str) -> dict[str, object]:
        """Replay a saved recipe, check precision and value digests and return the clean selector. Omit patch to restore."""
        kind, body = lab.record(patch)
        if kind != "patch":
            raise ValueError("expected patch ID")
        base = Matrix(**body["target"])
        candidate = lab.read(base.model_copy(update={"patch": patch}))
        clean = lab.read(base)
        return {
            "clean": body["target"],
            "precision": body["report"].get("precision", "fp32"),
            "storage_matches": lab.storage_digest(base)
            == body["report"]["storage_sha256"],
            "original_matches": digest(clean, "precision" in body)
            == body["report"]["before"],
            "overlay_matches": digest(candidate, "precision" in body)
            == body["report"]["after"],
        }

    @targeted(SAVE)
    def save_evidence(
        lab,
        level: Literal[
            "storage",
            "numerical",
            "structural",
            "functional",
            "behavioral",
            "causal",
            "generalization",
        ],
        question: str,
        results: dict,
        dataset: str | None = None,
        settings: str | None = None,
        patch: str | None = None,
    ) -> dict[str, object]:
        """Save a caller-supplied finding. Include the tensor selector, representation and analysis settings for reproducibility. Dataset is optional."""
        if patch is not None and lab.record(patch)[0] != "patch":
            raise ValueError("invalid patch")
        return {
            "id": lab.save(
                level,
                {
                    "question": question,
                    "dataset": dataset,
                    "settings": settings,
                    "results": results,
                    "patch": patch,
                },
            )
        }

    @targeted(READ)
    def search_evidence(
        lab, query: str = "", limit: Annotated[int, Field(ge=1, le=20)] = 5
    ) -> dict[str, object]:
        """Search local records by text, kind or ID for this checkpoint."""
        return {"records": lab.search(query, limit)}

    @targeted(READ)
    def read_record(
        lab, record_id: str, offset: Annotated[int, Field(ge=0)] = 0
    ) -> dict[str, object]:
        """Page through a verified local JSON record in chunks of 4000 characters."""
        from .experiments import encode

        kind, body = lab.record(record_id)
        data = encode(body)
        return {
            "kind": kind,
            "chunk": data[offset : offset + 4000],
            "next_offset": offset + 4000 if len(data) > offset + 4000 else None,
        }

    @targeted(READ)
    def compare_records(lab, record_ids: list[str]) -> dict[str, object]:
        """Compare saved experiments or findings for this base checkpoint. Check comparability before drawing conclusions."""
        return lab.compare_records(record_ids)

    for tool in (
        *behavior.TOOLS,
        decisions.answer_position_bias,
        decisions.decision_boundary_sensitivity,
        tracing.representation_invariance,
        tracing.layerwise_semantic_margin,
        causal.counterfactual_patch,
        causal.expert_causal_contribution,
        controls.random_control_distribution,
        semantic.semantic_answer_consistency,
    ):
        if tool is behavior.routing_summary:
            targeted(READ, execution=True)(routing_summary)
        else:
            targeted(READ, execution=True, inline=True)(tool)

    for tool in (manifests.save_manifest, manifests.save_outcomes):
        targeted(SAVE)(tool)
    targeted(READ)(manifests.export_experiment)
    for tool in (
        tracing.capture_representation_invariance,
        tracing.capture_layerwise_semantic_margin,
    ):
        targeted(READ, execution=True)(tool)

    action = ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=False,
    )

    @targeted(READ, execution=True)
    def job_catalog(lab) -> dict[str, object]:
        """Inspect support, requirements and options for each study on target_path."""
        return jobs.catalog(lab.model("base"))

    def start(lab, kind, options, capture_job_id=None):
        lab.protect(jobs.directory)
        return jobs.start(lab.model("base"), kind, options, capture_job_id)

    @targeted(action, execution=True)
    def job_start(
        lab,
        kind: Literal[
            "router",
            "scan",
            "functional",
            "contextual",
            "confirm",
            "reliability",
            "block_replay",
            "activation_patch_replay",
            "generate_with_interventions",
            "execution_invariance_test",
        ],
        options: dict | None = None,
        capture_job_id: str | None = None,
    ) -> dict[str, object]:
        """Launch one local study. See job_catalog for required options. Functional replay accepts a completed router capture job ID."""
        return start(lab, kind, options, capture_job_id)

    @targeted(action, execution=True)
    def block_replay(lab, plan: ReplayPlan) -> dict[str, object]:
        """Run paired decoder replay as a background job. Poll job_status with the returned job_id."""
        return start(lab, "block_replay", plan.model_dump(exclude_none=True))

    @targeted(action, execution=True)
    def activation_patch_replay(lab, plan: PatchPlan) -> dict[str, object]:
        """Patch token activations between prompts. Poll job_status for generated answers and control runs."""
        return start(lab, "activation_patch_replay", plan.model_dump(exclude_none=True))

    @targeted(action, execution=True)
    def generate_with_interventions(lab, plan: GenerationPlan) -> dict[str, object]:
        """Run greedy decoding with stop IDs, temporary edits or independent weight candidates. Delete zeroes and restores the selection. Poll job_status for answers and comparisons."""
        return start(
            lab, "generate_with_interventions", plan.model_dump(exclude_none=True)
        )

    @targeted(action, execution=True)
    def execution_invariance_test(lab, plan: InvariancePlan) -> dict[str, object]:
        """Check physical batch sizes, order, suffix, identity and intervention isolation. Poll job_status for numerical divergences."""
        return start(
            lab, "execution_invariance_test", plan.model_dump(exclude_none=True)
        )

    def check_job(job_id, target_path, **page):
        record = jobs.status(job_id, **page)
        if target_path is not None and (
            record["target_path"] != str(Path(target_path).expanduser().resolve())
            or record["checkpoint"] != Checkpoint(target_path).identity
        ):
            raise ValueError("Job belongs to another target")
        return record

    @server.tool(annotations=READ)
    def job_status(
        job_id: str,
        target_path: str | None = None,
        offset: Annotated[int, Field(ge=0)] = 0,
        limit: Annotated[int, Field(ge=1, le=32)] = 1,
    ) -> dict[str, object]:
        """Poll a session job. For completed intervention jobs, read result.rows and follow result.next_offset until null."""
        return check_job(job_id, target_path, offset=offset, limit=limit)

    @server.tool(annotations=action)
    def job_cancel(job_id: str, target_path: str | None = None) -> dict[str, object]:
        """Stop a session job by ID. Optionally verify the target."""
        check_job(job_id, target_path)
        return jobs.cancel(job_id)

    @server.tool(annotations=READ)
    def job_list(target_path: str | None = None) -> dict[str, object]:
        """List this session's recent jobs, optionally filtered by target."""
        result = jobs.listing()
        if target_path is not None:
            key = Checkpoint(target_path).identity
            result["jobs"] = [
                item
                for item in result["jobs"]
                if item["checkpoint"] == key
                and item["target_path"] == str(Path(target_path).expanduser().resolve())
            ]
        return result

    server.execution_tools.update({"job_status", "job_list", "job_cancel"})
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--db",
        type=Path,
        help="Private evidence database (default ~/.weightlab/experiments.sqlite3)",
    )
    parser.add_argument(
        "--jobs-dir",
        type=Path,
        help="Private experiment outputs (default ~/.weightlab/jobs)",
    )
    args = parser.parse_args()
    build(db=args.db, jobs_dir=args.jobs_dir).run(transport="stdio")


if __name__ == "__main__":
    main()
