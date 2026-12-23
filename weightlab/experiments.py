"""Immutable local experiment records and deterministic mixed-precision overlays."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, model_validator

from .precision import Decode, Precision, round_edit

Index = Annotated[int, Field(ge=0, strict=True)]
Span = tuple[Index, Index]


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Matrix(Spec):
    name: str = Field(min_length=1, max_length=1024)
    expert: Index | None = None
    rows: Span | None = None
    cols: Span | None = None
    source: Literal["base", "reference"] = "base"
    decode: Decode | None = None
    patch: str | None = Field(None, pattern="^[a-f0-9]{64}$")


class Edit(Spec):
    operation: Literal["scale", "row", "column", "weight", "singular", "rank_one"]
    factor: float
    index: Index | None = None
    column: Index | None = None
    left: list[float] | None = Field(None, max_length=65536)
    right: list[float] | None = Field(None, max_length=65536)

    @model_validator(mode="after")
    def arguments(self):
        expected = {
            "scale": set(),
            "rank_one": {"left", "right"},
            "weight": {"index", "column"},
        }.get(self.operation, {"index"})
        if self.model_fields_set.difference({"operation", "factor"}) != expected:
            raise ValueError(
                f"{self.operation} requires factor and {sorted(expected)} only"
            )
        if any(getattr(self, key) is None for key in expected):
            raise ValueError("missing edit argument")
        return self


class Limits(Spec):
    relative_norm: float = Field(default=0.1, ge=0)
    max_abs: float = Field(default=1, ge=0)
    changed: NonNegativeInt = 4194304


def digest(a, wide=False):
    return hashlib.sha256(
        np.ascontiguousarray(a, dtype="<f8" if wide else "<f4").tobytes()
    ).hexdigest()


def transform(
    a, edit, limits, precision: Precision | None = None, scale=None, zero_point=0
):
    original = np.asarray(a)
    with np.errstate(over="ignore"):
        x = original.astype(float if precision else np.float32, copy=False)
    if (
        precision is None
        and original.dtype.kind == "f"
        and original.itemsize > 4
        and not np.array_equal(original, x)
    ):
        raise ValueError(
            "FP32 overlay would round the F64 source before editing. "
            "Set precision explicitly to preserve untouched values."
        )
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Require a finite nonempty matrix")
    if precision is None and (scale is not None or zero_point):
        raise ValueError("Specify an output precision for scaling")
    if precision and np.abs(x).max() > 1e120:
        raise ValueError("Magnitude exceeds supported edit range")
    y = x.copy()
    op, f, i = edit.operation, edit.factor, edit.index
    if op == "scale":
        y *= f
    elif op == "row":
        y[i, :] *= f
    elif op == "column":
        y[:, i] *= f
    elif op == "weight":
        y[i, edit.column] *= f
    elif op == "rank_one":
        if (len(edit.left), len(edit.right)) != x.shape:
            raise ValueError("rank-one vector lengths must match selected matrix")
        y += f * np.outer(edit.left, edit.right)
    else:
        if min(x.shape) > 1024 or max(x.shape) > 16384 or i >= min(x.shape):
            raise ValueError("singular edit requires valid index and a smaller matrix")
        u, s, v = np.linalg.svd(x.astype(float), full_matrices=False)
        y += ((f - 1) * s[i]) * np.outer(u[:, i], v[i])
    if not np.isfinite(y).all():
        raise ValueError("nonfinite edit")
    rounding = {}
    if precision:
        y, rounding = round_edit(x, y, precision, scale, zero_point)
        if np.abs(y).max() > 1e120:
            raise ValueError("Magnitude exceeds supported edit range")
    delta = y.astype(float) - x
    if precision:
        # Scale before taking the norm so tiny FP64 changes do not underflow.
        def norm64(values):
            peak = float(np.max(np.abs(values)))
            return peak * float(np.linalg.norm(values / peak)) if peak else 0.0

        norm, size = norm64(x), norm64(delta)
    else:
        norm = float(np.linalg.norm(x.astype(float)))
        size = float(np.linalg.norm(delta))
    if not norm and size:
        raise ValueError("relative change undefined on a zero matrix")
    report = {
        "relative_norm": size / norm if norm else 0.0,
        "max_abs": float(np.abs(delta).max()),
        "changed": int(np.count_nonzero(delta)),
        **rounding,
        "before": digest(x, bool(precision)),
        "after": digest(y, bool(precision)),
    }
    for key, value in limits.model_dump().items():
        if report[key] > value:
            raise ValueError(f"{key} {report[key]} exceeds {value}")
    return y, report


def encode(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _fingerprint(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def _measurements(data):
    """Keep scalar measurements, excluding arrays, identifiers and booleans."""
    if not isinstance(data, dict):
        return {}
    out = {}
    for key, value in data.items():
        if (
            len(key) <= 96
            and type(value) in (int, float)
            and abs(value) <= (2**53 - 1 if type(value) is int else 1e300)
        ):
            out[key] = value
    return out


def _comparison_entry(key, kind, body, created):
    entry = {"id": key, "kind": kind, "created_utc": created}
    if kind == "patch":
        report = body["report"]
        context = {
            "target": body["target"],
            "clean": report["before"],
            "storage": report["storage_sha256"],
        }
        entry.update(
            precision=report.get("precision", "fp32"),
            operation=body["edit"]["operation"],
            overlay_sha256=report["after"],
            limits=body["limits"],
        )
        values = _measurements(report)
    else:
        results = body["results"]
        # Never infer alignment from matching metric names or the base ID alone.
        context = {
            "question": body.get("question"),
            "settings": body.get("settings"),
            "selector": results.get("selector"),
            "representation": results.get("representation"),
            "method": results.get("method"),
        }
        if body.get("dataset") is not None or kind in {
            "functional",
            "behavioral",
            "causal",
            "generalization",
        }:
            context["dataset"] = body.get("dataset")
        for field in ("reference_checkpoint", "capture_checkpoint", "split", "units"):
            if field in results:
                context[field] = results[field]
        entry.update(
            patch=body.get("patch"),
            question=str(body.get("question", ""))[:200],
            dataset=str(body.get("dataset") or "")[:128],
        )
        values = _measurements(results.get("metrics", results))
    entry["context_sha256"] = _fingerprint(context)
    entry["missing_context"] = [
        k for k, v in context.items() if not v or (isinstance(v, str) and not v.strip())
    ]
    return entry, values, context


class Lab:
    def __init__(self, base, db: Path, reference=None):
        self.models = {"base": base, "reference": reference}
        self.identity = base.identity
        self.db = Path(db).absolute()

    def _reader(self):
        # Quote paths containing '?' or '#' and forbid sqlite from creating a DB.
        return sqlite3.connect(self.db.as_uri() + "?mode=ro", uri=True)

    def save(self, kind, body):
        content = encode(body)
        if len(content.encode()) > 4_000_000:
            raise ValueError("record exceeds 4 MB")
        key = hashlib.sha256(encode([self.identity, kind, body]).encode()).hexdigest()
        self.db.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS records
                (id TEXT PRIMARY KEY, model TEXT, kind TEXT, body TEXT,
                created TEXT DEFAULT CURRENT_TIMESTAMP)""")
            conn.execute(
                "INSERT OR IGNORE INTO records(id,model,kind,body) VALUES (?,?,?,?)",
                (key, self.identity, kind, content),
            )
        return key

    def search(self, query, limit):
        if not self.db.exists():
            return []
        with closing(self._reader()) as conn:
            if not conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='records'"
            ).fetchone():
                return []
            rows = conn.execute(
                """SELECT id,kind,created,substr(body,1,1500),length(body)
                FROM records WHERE model=? AND (instr(lower(body),lower(?)) OR id=? OR kind=?)
                ORDER BY rowid DESC LIMIT ?""",
                (self.identity, query, query, query, limit),
            )
            return [
                {"id": k, "kind": t, "created": ts, "preview": b, "truncated": n > 1500}
                for k, t, ts, b, n in rows
            ]

    def record(self, key):
        kind, body, _ = self._verified_record(key)
        return kind, body

    def _verified_record(self, key):
        if not self.db.exists():
            raise ValueError("unknown record for this checkpoint")
        with closing(self._reader()) as conn:
            if not conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='records'"
            ).fetchone():
                raise ValueError("unknown record for this checkpoint")
            row = conn.execute(
                "SELECT kind,body,created FROM records WHERE id=? AND model=?",
                (key, self.identity),
            ).fetchone()
        if not row:
            raise ValueError("unknown record for this checkpoint")
        kind, body = row[0], json.loads(row[1])
        if (
            hashlib.sha256(encode([self.identity, kind, body]).encode()).hexdigest()
            != key
        ):
            raise ValueError("record integrity check failed")
        return kind, body, row[2]

    def compare_records(self, record_ids: list[str]):
        """Compare up to eight verified records to the first, scoped to this base."""
        if (
            not isinstance(record_ids, list)
            or not 2 <= len(record_ids) <= 8
            or any(not isinstance(k, str) or len(k) != 64 for k in record_ids)
            or len(set(record_ids)) != len(record_ids)
        ):
            raise ValueError("Supply 2 to 8 distinct record IDs, baseline first")
        entries = []
        baseline, base_context = {}, {}
        for key in record_ids:
            record = self._verified_record(key)
            if record[0] in {"manifest", "outcomes"}:
                raise ValueError("Use export_experiment for manifests and outcomes")
            entry, values, context = _comparison_entry(key, *record)
            if not entries:
                baseline, base_context = values, context
            else:
                reasons = []
                if entry["kind"] != entries[0]["kind"]:
                    reasons.append("different record kinds")
                if entry["missing_context"] or entries[0]["missing_context"]:
                    reasons.append("incomplete comparison context")
                changed = sorted(
                    k
                    for k in base_context.keys() | context.keys()
                    if encode(base_context.get(k)) != encode(context.get(k))
                )
                if changed:
                    reasons.append("different " + ", ".join(changed))
                common = sorted(baseline.keys() & values.keys())
                if not common:
                    reasons.append("no common scalar metrics")
                entry["comparable"] = not reasons
                entry["limitations"] = reasons
                if not reasons:
                    entry["delta_from_first"] = {
                        k: values[k] - baseline[k] for k in common[:24]
                    }
                    entry["omitted_deltas"] = max(0, len(common) - 24)
            entry["metrics"] = {k: values[k] for k in sorted(values)[:24]}
            entry["omitted_metrics"] = max(0, len(values) - 24)
            entries.append(entry)
        return {
            "checkpoint": self.identity,
            "baseline": record_ids[0],
            "records": entries,
            "scope": (
                "Candidate minus first record. Record content hashes verified. "
                "Metadata equality does not verify caller alignment, grading, "
                "significance or current checkpoint bytes. Recheck patches with verify_patch."
            ),
        }

    def storage_digest(self, m):
        raw = self.read(m.model_copy(update={"patch": None}), raw=True)
        return hashlib.sha256(raw.tobytes()).hexdigest()

    def read(self, m, raw=False):
        model = self.models[m.source]
        if model is None:
            raise ValueError("start with --reference to use a reference checkpoint")
        if raw and m.patch:
            raise ValueError("An overlay has no stored representation")
        a = model.read(
            m.name,
            expert=m.expert,
            rows=list(m.rows) if m.rows else None,
            cols=list(m.cols) if m.cols else None,
            raw=raw,
            decode=m.decode,
        )
        if not m.patch:
            return a
        kind, body = self.record(m.patch)
        if kind != "patch" or m.model_copy(update={"patch": None}) != Matrix(
            **body["target"]
        ):
            raise ValueError("patch must match the exact tensor and slice")
        if (
            digest(a, "precision" in body) != body["report"]["before"]
            or self.storage_digest(m) != body["report"]["storage_sha256"]
        ):
            raise ValueError("source matrix changed")
        y, report = transform(
            a,
            Edit(**body["edit"]),
            Limits(**body["limits"]),
            **body.get("precision", {}),
        )
        if report["after"] != body["report"]["after"] or report.get(
            "code_sha256"
        ) != body["report"].get("code_sha256"):
            raise ValueError("overlay reproducibility check failed")
        return y

    def propose(
        self,
        m,
        edit,
        hypothesis,
        limits,
        persist,
        precision=None,
        scale=None,
        zero_point=0,
    ):
        if m.patch or m.source != "base":
            raise ValueError("choose a clean base matrix")
        if precision is None and m.decode:
            precision = "fp64"
        _, report = transform(self.read(m), edit, limits, precision, scale, zero_point)
        report["storage_sha256"] = self.storage_digest(m)
        body = {
            "target": m.model_dump(mode="json", exclude={"patch"}),
            "edit": edit.model_dump(exclude_none=True),
            "hypothesis": hypothesis,
            "limits": limits.model_dump(),
            "report": report,
        }
        if precision:
            body["precision"] = {
                key: report[key] for key in ("precision", "scale", "zero_point")
            }
        return {
            "report": report,
            "patch": self.save("patch", body) if persist else None,
            "target": body["target"],
            "precision": report.get("precision", "fp32").upper() + " overlay",
        }
