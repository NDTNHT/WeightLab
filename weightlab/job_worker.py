"""One experiment per process. Return summaries and bounded intervention rows."""

import json
import sys
import time
from pathlib import Path
from statistics import median
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .intervention_plan import PLANS
from .limits import MAX_EXPERTS, MAX_PROBE_ROWS, MAX_REPLAY_LAYERS

PLAN_BYTES = 8 << 20
ROW_BYTES = 2 << 20
JOB_BYTES = 32 << 20
PROGRESS_BYTES = 512


def _intervention_plan(options):
    model = PLANS[options["kind"]]
    return model.model_validate({k: v for k, v in options.items() if k != "kind"})


class _Options(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _Progress(_Options):
    """Only transmit execution coordinates, never prompt text or token values."""

    mode: str = Field(pattern=r"^[a-z][a-z0-9_]{0,47}$")
    offset: int = Field(ge=0, lt=2**31)
    batch_size: int = Field(ge=1, lt=2**31)
    token: int = Field(ge=1, lt=2**31)
    tokens: int = Field(ge=1, lt=2**31)
    block: int = Field(ge=1, lt=2**31)
    blocks: int = Field(ge=1, lt=2**31)
    candidate: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.-]{1,64}$")

    @classmethod
    def parse_event(cls, event):
        try:
            detail = cls.model_validate(event)
        except ValueError:
            raise ValueError("Invalid progress coordinates") from None
        if detail.token > detail.tokens or detail.block > detail.blocks:
            raise ValueError("Progress exceeds total")
        return detail

    def label(self):
        prefix = f"{self.candidate} " if self.candidate else ""
        return (
            f"{prefix}{self.mode} at row {self.offset + 1}, "
            f"token {self.token}/{self.tokens}, block {self.block}/{self.blocks}"
        )


class _Scan(_Options):
    kind: Literal["scan"]
    start: int = Field(default=0, ge=0, le=1_000_000)
    count: int | None = Field(default=None, ge=1, le=MAX_PROBE_ROWS)
    factor: float = Field(ge=0, lt=1)
    top_k: int | None = Field(default=None, ge=1, lt=MAX_EXPERTS)


class _Router(_Scan):
    kind: Literal["router"]
    count: int | None = Field(default=None, ge=1, le=MAX_PROBE_ROWS)
    layer: int = Field(ge=0, lt=2**31)
    expert: int = Field(ge=0, lt=MAX_EXPERTS)
    seed: int = Field(default=42, ge=0, lt=2**32)
    controls: int | None = Field(default=None, ge=1, le=32)


class _Functional(_Scan):
    kind: Literal["functional"]
    start: int | None = Field(default=None, ge=0, le=1_000_000)
    count: int | None = Field(default=None, ge=1, le=MAX_PROBE_ROWS)
    expert: int = Field(ge=0, lt=MAX_EXPERTS)
    factor: float = Field(ge=0, le=1)
    controls: int | None = Field(default=None, ge=1, le=16)
    layers: list[int] = Field(min_length=1, max_length=MAX_REPLAY_LAYERS)

    @field_validator("layers")
    @classmethod
    def check_layers(cls, layers):
        if len(set(layers)) != len(layers) or not all(0 <= i < 2**31 for i in layers):
            raise ValueError("Expected distinct layer indices within the decoder")
        return layers


class _Study(_Options):
    layer: int = Field(ge=0)
    expert: int | None = Field(default=None, ge=0, lt=MAX_EXPERTS)
    factor: float = Field(ge=0, lt=1)
    pilot_count: int | None = Field(default=None, ge=1, le=MAX_PROBE_ROWS)
    capture_layers: list[int] | None = Field(default=None, max_length=MAX_REPLAY_LAYERS)
    bypass_layers: list[int] | None = Field(default=None, max_length=MAX_REPLAY_LAYERS)
    development_per_domain: int | None = Field(default=None, ge=4, le=16, multiple_of=4)
    confirmation_per_domain: int | None = Field(
        default=None, ge=4, le=112, multiple_of=4
    )
    rotations: int | None = Field(default=None, ge=0, le=448)
    reliability_per_family: int | None = Field(default=None, ge=4, le=16, multiple_of=4)
    doses: list[int] | None = Field(default=None, min_length=1, max_length=8)
    kind: Literal["contextual", "confirm", "reliability"]


def study_fields(kind, backend=None):
    fields = {"layer", "factor"} | {
        "contextual": {"pilot_count", "capture_layers"},
        "confirm": {
            "rotations",
            "development_per_domain",
            "confirmation_per_domain",
            "doses",
        },
        "reliability": {"bypass_layers", "reliability_per_family"},
    }[kind]
    if backend != "transformers":
        fields.add("expert")
    return fields


PROBES = {"router": _Router, "scan": _Scan, "functional": _Functional}


def parse_options(options: dict) -> dict:
    """Normalize only the requested runner's fields; paths are never options."""
    valid = isinstance(options, dict) and isinstance(options.get("kind"), str)
    if not valid:
        raise ValueError("Expected job options with a kind")
    kind = options["kind"]
    if kind in PLANS:
        plan = _intervention_plan(options)
        return {"kind": kind, **plan.model_dump(exclude_none=True)}
    if kind == "block_replay":
        from .block_replay import ReplayPlan

        plan = ReplayPlan.model_validate(
            {k: v for k, v in options.items() if k != "kind"}
        )
        return {"kind": kind, **plan.model_dump(exclude_none=True)}
    if kind in ("contextual", "confirm", "reliability"):
        if options.keys() - study_fields(kind) - {"kind"}:
            raise ValueError("Unsupported option for this study")
        return _Study.model_validate(options).model_dump(exclude_none=True)
    model = PROBES.get(kind)
    if model is None:
        raise ValueError("Unknown job kind")
    return model.model_validate(options).model_dump()


def _fields(record, *names):
    return {name: record[name] for name in names}


def _forward(kind, root, output, **settings):
    from .adapters import evaluate_study

    result = evaluate_study(root, output, kind, **settings)
    if result is not None:
        return result
    filename = "report.json" if kind == "contextual" else "summary.json"
    report = json.loads((output / filename).read_text(encoding="utf-8"))
    if kind == "contextual":
        return {
            "count": len(report["questions"]),
            "correct": {
                name: score["correct"] for name, score in report["scores"].items()
            },
            "target": _fields(
                report["edits"]["target"],
                "before",
                "after",
                "set_changes",
                "last_changes",
            ),
        }
    if kind == "confirm":
        locked = json.loads((output / "locked.json").read_text(encoding="utf-8"))
        return {
            **_fields(locked, "n", "rotation"),
            "results": {
                name: _fields(
                    score,
                    "correct",
                    "changes",
                    "repairs",
                    "losses",
                    "p",
                    "rotation_correct",
                    "consistent",
                )
                for name, score in report["results"].items()
            },
        }
    return {
        **_fields(
            report,
            "dev",
            "holdout",
            "temperature",
            "conditional_n",
            "consistent",
            "always_correct",
            "direct_correct",
        ),
        "conditions": {
            name: _fields(score, "correct", "ece5", "nll", "brier", "repairs", "losses")
            for name, score in report["conditions"].items()
        },
    }


def _run(root, output, captures, kind, **settings):
    if kind == "router":
        from .checkpoint import Checkpoint
        from .expert_scan import router_names
        from .runner import replay

        cp = Checkpoint(root)
        embedding, prefix = router_names(cp)
        layer = settings.pop("layer")
        start = settings.pop("start")
        count = settings.pop("count")
        if count is None:
            count = min(128, cp.tensors[embedding].shape[0] - start)
        report = replay(
            root,
            output,
            router=prefix.format(layer) + "gate.weight",
            embedding=embedding,
            tokens=list(range(start, start + count)),
            **settings,
        )
        return {
            "layer": layer,
            "top_k": report["spec"]["top_k"],
            "count": count,
            "target": _fields(
                report["target"],
                "row",
                "baseline_selections",
                "edited_selections",
                "changed_sets",
                "changed_winners",
                "weight_delta_l2",
            ),
            "control_median_changed_sets": median(
                row["changed_sets"] for row in report["controls"]
            ),
        }
    if kind == "scan":
        from .expert_scan import scan

        report = scan(root, output, **settings)
        return {
            **_fields(report, "layers", "positions", "top_k", "count_per_window"),
            "candidates_by_screen_changes": [
                _fields(row, "layer", "expert", "screen_changes", "repeat_changes")
                for row in report["candidates_by_screen_changes"]
            ],
        }
    if kind == "functional":
        from .functional import replay

        report = replay(root, output, captures=captures, **settings)
        return {
            **_fields(report, "input_kind", "start", "count", "top_k"),
            "layers": [
                {
                    **_fields(
                        row, "layer", "baseline_output_l2", "control_median_delta_l2"
                    ),
                    "target": _fields(
                        row["target"],
                        "expert",
                        "before",
                        "after",
                        "changed_sets",
                        "changed_winners",
                        "output_delta_l2",
                        "relative_shift",
                    ),
                }
                for row in report["layers"]
            ],
        }
    if kind == "block_replay":
        from .block_replay import evaluate

        return evaluate(root, output, **settings)
    return _forward(kind, root, output, **settings)


def _intervene(cp, output, options):
    from .intervention_engine import evaluate

    count = size = 0
    last_update = 0.0

    def progress(event):
        nonlocal last_update
        now = time.monotonic()
        # Keep both token boundaries and sample intermediate blocks on fast devices.
        if event["block"] not in (1, event["blocks"]) and now - last_update < 0.1:
            return
        detail = _Progress.parse_event(event)
        print("PROGRESS " + detail.model_dump_json(exclude_none=True), flush=True)
        last_update = now

    def emit(row):
        nonlocal count, size
        if not isinstance(row, dict):
            raise TypeError("Expected an experiment result object")
        payload = json.dumps(row, allow_nan=False, separators=(",", ":"))
        size += len(payload)
        if len(payload) > ROW_BYTES or size > JOB_BYTES:
            raise ValueError(
                "Answer data too large. Split the dataset or reduce max_new_tokens"
            )
        print("ROW " + payload, flush=True)
        count += 1

    plan = _intervention_plan(options)
    plan.preflight(cp)
    summary = evaluate(cp, output, options["kind"], plan, emit, progress=progress)
    return summary, count


def main(argv=None):
    from .checkpoint import Checkpoint

    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (4, 5):
        raise ValueError("Expected ROOT OUTPUT CHECKPOINT_ID OPTIONS_JSON [CAPTURES]")
    source = args[3]
    if source == "-":
        source = sys.stdin.read(PLAN_BYTES + 1)
        if len(source) > PLAN_BYTES:
            raise ValueError("Intervention plan exceeds input limit")
    options = parse_options(json.loads(source))
    kind = options["kind"]
    captures = None
    if len(args) == 5:
        if kind != "functional" or not args[4]:
            raise ValueError("Capture directory only accepted for functional jobs")
        captures = Path(args[4]).resolve(strict=True)
    root = Path(args[0]).resolve(strict=True)
    dest = Path(args[1])
    output = dest.resolve()
    if (
        dest.is_symlink()
        or output.exists()
        or output.is_relative_to(root)
        or (captures is not None and output.is_relative_to(captures))
    ):
        raise ValueError("Choose a fresh output directory outside inputs")
    print("Checking checkpoint", flush=True)
    cp = Checkpoint(root)
    if cp.identity != args[2]:
        raise ValueError("Checkpoint identity mismatch")
    print(f"Running {kind}", flush=True)
    result = {"kind": kind}
    if kind in PLANS:
        summary, result["total"] = _intervene(cp, output, options)
    else:
        summary = _run(root, output, captures, **options)
    if Checkpoint(root).identity != args[2]:
        raise ValueError("Checkpoint changed during job")
    artifacts = sorted(
        path.relative_to(output).as_posix()
        for path in output.rglob("*")
        if path.is_file() and path.resolve() == path
    )
    result.update(summary=summary, artifacts=artifacts)
    line = "RESULT " + json.dumps(result, allow_nan=False, separators=(",", ":"))
    if len(line.encode()) > 12000:
        raise ValueError("Worker result exceeds size limit")
    print(line, flush=True)


if __name__ == "__main__":
    try:
        main()
    except (
        ImportError,
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        KeyError,
        IndexError,
        AttributeError,
        MemoryError,
    ) as exc:
        reason = (
            str(exc).strip().splitlines()[0][:240]
            if str(exc).strip()
            else type(exc).__name__
        )
        missing = getattr(exc, "name", None) if isinstance(exc, ImportError) else None
        print(
            "UNSUPPORTED "
            + json.dumps(
                {
                    "supported": False,
                    "unsupported_reason": reason,
                    "missing_requirements": [missing or reason],
                }
            ),
            flush=True,
        )
        raise SystemExit(1) from None
