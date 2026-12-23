"""Local stdio MCP server. The operator chooses paths at startup."""

import argparse
import hashlib
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from . import behavior, comparison, mathops, randomized, streaming
from .checkpoint import Checkpoint
from .experiments import Edit, Lab, Limits, Matrix, digest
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


def build(lab: Lab, captures=None, *, evaluation=False, jobs=None):
    @asynccontextmanager
    async def lifespan(_server):
        try:
            yield {}
        finally:
            if jobs is not None:
                jobs.close()

    server = FastMCP(
        "weightlab",
        lifespan=lifespan,
        instructions=(
            "Analyze raw neural weights for the user's stated objective. Start with checkpoint_summary "
            "and tensor_inventory. Use inspect_region for exact stored bytes on any axis and "
            "matrix_stats for decoded values. Bounds are zero-based half-open. Roles are inferred. "
            "Use tensor_statistics for whole tensors and compare_layers to locate differences. "
            "Verify coordinate alignment before interpreting them. Keep previews unsaved. "
            "Persist only when requested. Patches are separate overlays."
        ),
    )

    def model(source):
        cp = lab.models[source]
        if cp is None:
            raise ValueError("reference checkpoint was not configured")
        return cp

    def batch(value):
        if isinstance(value, Matrix):
            if captures is None or value.patch or value.source != "base":
                raise ValueError("use an unpatched capture with --captures")
            return captures.read(
                value.name,
                expert=value.expert,
                decode=value.decode,
                rows=list(value.rows) if value.rows else None,
                cols=list(value.cols) if value.cols else None,
            )
        return value

    def provenance(cp, m, a, **kwargs):
        return _provenance(cp, m, a, lab=lab, **kwargs)

    def measure(matrix, operation, **options):
        values = lab.read(matrix)
        return {
            **operation(values, **options),
            **provenance(model(matrix.source), matrix, values),
            "computation_dtype": "float64",
        }

    @server.tool(annotations=READ)
    def checkpoint_digest(source: Source = "base") -> dict[str, object]:
        """Stream all configured file bytes for a content fingerprint. Expensive. Use only for full checkpoint identity checks."""
        return {**model(source).content_digest(), "source": source}

    @server.tool(annotations=READ)
    def tensor_statistics(
        name: str,
        source: Source = "base",
        bins: int = 32,
        percentiles: list[float] | None = None,
        raw: bool = False,
        decode: Decode | None = None,
    ) -> dict[str, object]:
        """Stream a whole tensor, including large tensors. Return moments, histogram and percentiles. Use raw for unscaled storage."""
        cp = model(source)
        return {
            **streaming.tensor_statistics(
                cp, name, bins=bins, percentiles=percentiles, raw=raw, decode=decode
            ),
            "checkpoint": cp.identity,
            "source": source,
        }

    @server.tool(annotations=READ)
    def compare_layers(
        query: str = "", offset: int = 0, limit: int = 25, by_layer: bool = False
    ) -> dict[str, object]:
        """Screen decoded differences against --reference. Default pages by tensor. by_layer=true scans all matching tensors of each selected layer and returns aggregates plus exclusion examples. Check alignment separately."""
        ref = model("reference")
        return {
            **comparison.compare_layers(
                model("base"),
                ref,
                query=query,
                offset=offset,
                limit=limit,
                by_layer=by_layer,
            ),
            "base_identity": lab.identity,
            "reference_identity": ref.identity,
        }

    @server.tool(annotations=READ)
    def quantization_error(
        name: str,
        reference_name: str | None = None,
        expert: int | None = None,
        block_size: list[int] | None = None,
        top: int = 10,
        decode: Decode | None = None,
        reference_decode: Decode | None = None,
    ) -> dict[str, object]:
        """Measure decoded base error per block against an aligned --reference matrix. Check that quantization is the only change before attributing drift."""
        ref = model("reference")
        return {
            **comparison.quantization_error(
                model("base"),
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

    @server.tool(annotations=READ)
    def randomized_spectrum(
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
        cp = model(source)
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

    @server.tool(annotations=READ)
    def checkpoint_summary(source: Source = "base") -> dict[str, object]:
        """Inspect checkpoint configuration and header totals, including auxiliary tensors."""
        return {
            **model(source).summary(),
            "captures": captures.summary() if captures else None,
        }

    @server.tool(annotations=READ)
    def tensor_inventory(
        query: str = "",
        offset: int = 0,
        limit: int = 25,
        source: Literal["base", "reference", "captures"] = "base",
    ) -> dict[str, object]:
        """Page through names, inferred roles, dtypes, shapes and shard locations. Filter by substring."""
        cp = captures if source == "captures" else model(source)
        if cp is None:
            raise ValueError("no captures configured")
        return cp.inventory(query, offset, limit)

    @server.tool(annotations=READ)
    def inspect_region(
        region: Region,
        offset: Annotated[int, Field(ge=0)] = 0,
        count: Annotated[int, Field(ge=1, le=64)] = 8,
    ) -> dict[str, object]:
        """Inspect stored values, bytes, absolute coordinates, finite extrema and counts. Supply one [start, stop] per axis or omit bounds for a small tensor. Offset pages the row-major preview."""
        return Selection(model(region.source), region).report(offset, count)

    @server.tool(annotations=READ)
    def compare_tensor_storage(
        left: Region, right: Region, limit: Annotated[int, Field(ge=1, le=32)] = 8
    ) -> dict[str, object]:
        """Compare equal-shape and equal-dtype regions byte for byte. Includes signed zero and NaN payload differences. FP8 scales are separate tensors."""
        return compare_storage(
            Selection(model(left.source), left),
            Selection(model(right.source), right),
            limit,
        )

    @server.tool(annotations=READ)
    def tensor_preview(
        matrix: Matrix,
        raw: bool = False,
        count: Annotated[int, Field(ge=1, le=64)] = 16,
    ) -> dict[str, object]:
        """Preview at most 64 row-major values. Raw returns unscaled numbers and exact byte hex."""
        a = lab.read(matrix, raw)
        v = a.reshape(-1)[:count]
        return {
            **provenance(model(matrix.source), matrix, a, raw=raw),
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

    @server.tool(annotations=READ)
    def matrix_stats(matrix: Matrix) -> dict[str, object]:
        """Summarize a decoded vector or matrix. Coordinate indices are relative to the selected slice."""
        return measure(matrix, mathops.stats)

    @server.tool(annotations=READ)
    def matrix_spectrum(matrix: Matrix, k: int = 10) -> dict[str, object]:
        """Compute thin SVD, squared energy, effective rank and up to 64 leading values."""
        return measure(matrix, mathops.spectrum, k=k)

    @server.tool(annotations=READ)
    def compare_matrices(
        reference: Matrix, candidate: Matrix, k: int = 10, inputs: Batch | None = None
    ) -> dict[str, object]:
        """Measure candidate error against reference and optional output drift on shared input rows or a capture."""
        a, b = lab.read(reference), lab.read(candidate)
        return {
            **mathops.compare(a, b, k, batch(inputs)),
            "alignment": comparison.alignment_diagnostics(a, b),
            "reference": provenance(model(reference.source), reference, a),
            "candidate": provenance(model(candidate.source), candidate, b),
            "computation_dtype": "float64",
        }

    @server.tool(annotations=READ)
    def expert_replay(
        gate: Matrix,
        up: Matrix,
        down: Matrix,
        inputs: Batch,
        neuron: int | None = None,
        factor: float = 1.0,
        other_inputs: Batch | None = None,
    ) -> dict[str, object]:
        """Replay a bias-free SwiGLU expert on rows or named captures. Optionally patch an aligned donor neuron, then scale."""
        selectors = {"gate": gate, "up": up, "down": down}
        weights = {key: lab.read(m) for key, m in selectors.items()}
        return {
            **mathops.replay(
                **weights,
                inputs=batch(inputs),
                neuron=neuron,
                factor=factor,
                other_inputs=batch(other_inputs),
            ),
            "matrices": {
                key: provenance(model(m.source), m, weights[key])
                for key, m in selectors.items()
            },
            "computation_dtype": "float64",
        }

    @server.tool(annotations=READ)
    def analyze_capture(
        analysis: Literal["activation", "routing", "contrast"],
        observed: Matrix,
        reference: Matrix | None = None,
        k: int = 1,
        groups: behavior.Groups | None = None,
        trials: behavior.Trials = 1,
    ) -> dict[str, object]:
        """Analyze named captures. Contrast subtracts paired reference rows, optionally grouping tokens by prompt ID and correcting across planned trials. Routing requires full probabilities."""
        if analysis != "contrast" and (groups is not None or trials != 1):
            raise ValueError("groups and trials apply to contrast only")
        x, y = batch(observed), batch(reference)
        if x.size > 262144 or (y is not None and y.size > 262144):
            raise ValueError("select at most 262144 entries per capture")
        a, b = x.tolist(), None if y is None else y.tolist()
        if analysis == "routing":
            report = behavior.routing_summary(a, k=k, reference=b)
        elif analysis == "contrast":
            if b is None:
                raise ValueError("supply matched reference observations")
            report = behavior.activation_contrast(a, b, groups=groups, trials=trials)
        else:
            report = behavior.activation_summary(a, reference=b)
        report["capture_checkpoint"] = captures.identity
        report["observed"] = provenance(captures, observed, x)
        if reference is not None:
            report["reference"] = provenance(captures, reference, y)
        report["computation_dtype"] = "float64"
        return report

    @server.tool(annotations=SAVE)
    def propose_patch(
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

    @server.tool(annotations=READ)
    def verify_patch(patch: str) -> dict[str, object]:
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

    @server.tool(annotations=SAVE)
    def save_evidence(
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

    @server.tool(annotations=READ)
    def search_evidence(
        query: str = "", limit: Annotated[int, Field(ge=1, le=20)] = 5
    ) -> dict[str, object]:
        """Search local records by text, kind or ID for this checkpoint."""
        return {"records": lab.search(query, limit)}

    @server.tool(annotations=READ)
    def read_record(
        record_id: str, offset: Annotated[int, Field(ge=0)] = 0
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

    @server.tool(annotations=READ)
    def compare_records(record_ids: list[str]) -> dict[str, object]:
        """Compare saved experiments or findings for this base checkpoint. Check comparability before drawing conclusions."""
        return lab.compare_records(record_ids)

    for tool in behavior.ANALYSIS_TOOLS:
        server.add_tool(tool, annotations=READ)
    if evaluation:
        from . import causal, controls, decisions, manifests, semantic, tracing

        manifests.register(server, lab, READ, SAVE)
        tracing.register(server, captures, READ)

        for tool in (
            *behavior.EVALUATION_TOOLS,
            decisions.answer_position_bias,
            decisions.decision_boundary_sensitivity,
            tracing.representation_invariance,
            tracing.layerwise_semantic_margin,
            causal.counterfactual_patch,
            causal.expert_causal_contribution,
            controls.random_control_distribution,
            semantic.semantic_answer_consistency,
        ):
            server.add_tool(tool, annotations=READ)
    if jobs is not None:
        jobs.register(server, READ)
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, help="Initial model, named default in a registry"
    )
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Register a local checkpoint. Repeat for model_list and model_select. The first model starts active when --checkpoint is omitted.",
    )
    parser.add_argument(
        "--model-captures",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Assign an independent captures directory to a registered model.",
    )
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--captures", type=Path)
    parser.add_argument(
        "--evaluation",
        action="store_true",
        help="Enable behavioral evaluation, manifest and outcome storage, tracing and matched controls",
    )
    parser.add_argument(
        "--db", type=Path, default=Path.home() / ".weightlab" / "experiments.sqlite3"
    )
    parser.add_argument(
        "--jobs-dir",
        type=Path,
        help="Enable local experiment jobs under this private directory",
    )
    parser.add_argument(
        "--gpu-jobs",
        "--inference-jobs",
        action="store_true",
        help="Also enable local model inference jobs (requires --jobs-dir)",
    )
    args = parser.parse_args()
    if args.gpu_jobs and args.jobs_dir is None:
        parser.error("--gpu-jobs requires --jobs-dir")
    if args.model:
        from .registry import registry_server

        try:
            server = registry_server(
                args.model,
                args.db,
                checkpoint=args.checkpoint,
                reference=args.reference,
                captures=args.captures,
                model_captures=args.model_captures,
                evaluation=args.evaluation,
                jobs_dir=args.jobs_dir,
                gpu=args.gpu_jobs,
            )
        except (OSError, ValueError, TypeError) as error:
            parser.error(str(error))
        server.run(transport="stdio")
        return
    if not args.checkpoint:
        parser.error("supply --checkpoint or one or more --model NAME=PATH entries")
    if args.model_captures:
        parser.error("--model-captures requires --model")
    for root in (args.checkpoint, args.reference, args.captures):
        if root and args.db.resolve().is_relative_to(root.resolve()):
            parser.error(
                "store the evidence database outside model and capture directories"
            )
    lab = Lab(
        Checkpoint(args.checkpoint),
        args.db,
        Checkpoint(args.reference) if args.reference else None,
    )
    captures = Checkpoint(args.captures) if args.captures else None
    jobs = None
    if args.jobs_dir is not None:
        from .jobs import Jobs

        jobs = Jobs(
            lab.models["base"],
            args.jobs_dir,
            gpu=args.gpu_jobs,
            protected=(args.reference, args.captures),
        )
    build(lab, captures, evaluation=args.evaluation, jobs=jobs).run(transport="stdio")


if __name__ == "__main__":
    main()
