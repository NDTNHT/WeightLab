"""Supervise one local worker. No shell, caller-chosen paths or commands."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from threading import Lock, Thread
from typing import Literal
from uuid import uuid4

from mcp.types import ToolAnnotations

from .job_worker import parse_options, study_fields

KINDS = {
    "router": "Phase 3: single main router on embeddings, not inference",
    "scan": "Phase 3B: all-layer projection and routing scan; reads all routed projections",
    "functional": "Phase 4: routed mixture on embeddings or contextual captures",
    "contextual": "Phase 5: decoder pilot with paired edits and input captures",
    "confirm": "Phase 6: decoder sweep and held-out confirmation (long running)",
    "reliability": "Phase 7: answer rotations, calibration, direct answers and layer interventions",
    "block_replay": "Temporarily edit one text decoder block. Replay all later blocks and compare A-D scores. Use a relative parameter name or operation=residual.",
}
GPU = {"contextual", "confirm", "reliability", "block_replay"}
LIMIT = 32


def _worker(cp, output, settings, capture):
    args = [
        sys.executable,
        "-B",
        "-u",
        "-m",
        "weightlab.job_worker",
        str(cp.root),
        str(output),
        cp.identity,
        json.dumps(settings, allow_nan=False),
    ]
    if capture is not None:
        args.append(str(capture))
    return subprocess.Popen(
        args,
        cwd=Path(__file__).resolve().parent.parent,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env={
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONIOENCODING": "utf-8",
        },
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)


class Jobs:
    def __init__(self, cp, directory, *, gpu=False, protected=()):
        self.cp = cp
        self.directory = Path(directory).resolve()
        if any(
            self.directory.is_relative_to(Path(x).resolve())
            for x in (cp.root, *protected)
            if x is not None
        ):
            raise ValueError(
                "Choose a jobs directory outside model, reference and capture directories"
            )
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.gpu = gpu
        self.lock = Lock()
        self.closed = False
        self.active = None
        self.records = {}

    def catalog(self):
        kinds = {}
        for k, description in KINDS.items():
            enabled = k not in GPU or self.gpu
            if k == "block_replay":
                from .block_replay import replay_catalog

                kinds[k] = replay_catalog(self.cp, enabled, description)
                continue
            defaults = parse_options({"kind": k}, allow_gpu=True) if enabled else {}
            if k in GPU and enabled:
                from .adapters import adapter
                from .job_worker import _GPU

                try:
                    backend, _, depth = adapter(self.cp)
                    description += f". {backend}, {depth} blocks. " + (
                        "Scales decoder residual updates."
                        if backend == "transformers"
                        else "Scales a router row."
                    )
                except (ValueError, TypeError, AttributeError) as exc:
                    enabled = False
                    description += f". {exc}"
            if k not in GPU and hasattr(self.cp, "tensors"):
                from .expert_scan import layout, router_layers, router_names, scan_count

                try:
                    layers = router_layers(self.cp)
                    vocab = self.cp.tensors[router_names(self.cp)[0]].shape[0]
                    if k == "router":
                        defaults.update(layer=layers[0], count=min(128, vocab))
                    else:
                        layout(self.cp)
                        if k == "scan":
                            defaults.update(count=scan_count(vocab))
                    description += f". {len(layers)} routed blocks."
                except (
                    ValueError,
                    TypeError,
                    AttributeError,
                    KeyError,
                    IndexError,
                ) as exc:
                    enabled = False
                    description += f". {exc}"
            if k == "router":
                from .expert_scan import routing_top_k

                try:
                    defaults["top_k"] = routing_top_k(self.cp)
                except (ValueError, TypeError, AttributeError):
                    description += (
                        ". Supply top_k explicitly (no unambiguous routing config)."
                    )
                description += " Null controls uses up to eight other experts."
            elif k == "functional":
                description += ". Automatic start skips both default scan windows for embeddings or starts at zero for captures. Null layers selects first, middle and last or all captured layers. Null count uses remaining rows up to the probe limit. Null controls uses up to eight other experts."
            kinds[k] = {
                "description": description,
                "enabled": enabled,
                "gpu": k in GPU,
                "defaults": {key: v for key, v in defaults.items() if key != "kind"},
            }
            if k in GPU and enabled:
                from .swift_settings import resolve

                fields = study_fields(k, backend)
                schema = _GPU.model_json_schema()["properties"]
                opts = resolve(depth, backend, resolve_device=False).model_dump(
                    mode="json"
                )
                kinds[k].update(
                    backend=backend,
                    options={f: schema[f] for f in sorted(fields)},
                    defaults={f: opts[f] for f in sorted(fields)},
                )
        return {
            "experiments": kinds,
            "checkpoint": self.cp.identity,
            "concurrency": 1,
            "retained_jobs": LIMIT,
            "scope": "One server session. Fixed programs only. Output persists locally.",
        }

    def _get(self, job_id):
        if job_id not in self.records:
            raise ValueError("Unknown or expired job ID")
        return self.records[job_id]

    def start(self, kind, options=None, capture_job_id=None):
        if kind not in KINDS or (kind in GPU and not self.gpu):
            raise ValueError(
                "Unknown or disabled experiment: check job_catalog and --gpu-jobs"
            )
        if options is None:
            options = {}
        if not isinstance(options, dict) or "kind" in options:
            raise ValueError("Specify kind separately")
        if capture_job_id is not None and kind != "functional":
            raise ValueError("Only functional replay accepts captures")
        settings = parse_options({"kind": kind, **options}, allow_gpu=self.gpu)
        if kind == "block_replay":
            from .block_replay import ReplayPlan

            ReplayPlan.model_validate(options).preflight(self.cp)
        elif kind in GPU and hasattr(self.cp, "tensors"):
            from .adapters import adapter
            from .swift_settings import resolve

            backend, _, depth = adapter(self.cp)
            if options.keys() - study_fields(kind, backend):
                raise ValueError("Unsupported option for this adapter")
            resolve(depth, backend, options, resolve_device=False)
        with self.lock:
            if self.closed or self.active:
                raise ValueError("Server closed or experiment already running")
            capture = None
            if capture_job_id is not None:
                prev = self._get(capture_job_id)
                if prev["kind"] != "contextual" or prev["status"] != "completed":
                    raise ValueError(
                        "Use a completed contextual job for functional replay"
                    )
                if prev.get("result", {}).get("summary", {}).get("capture_kind"):
                    raise ValueError(
                        "Functional replay requires router inputs, not decoder block inputs"
                    )
                capture = self.directory / capture_job_id / "captures"
                if capture.resolve() != capture or not capture.is_dir():
                    raise ValueError("Missing or redirected captures")
            if self.directory.resolve() != self.directory:
                raise ValueError("Jobs directory changed")
            uid = uuid4().hex
            path = self.directory / uid
            proc = _worker(self.cp, path, settings, capture)
            record = {
                "job_id": uid,
                "kind": kind,
                "status": "running",
                "progress": "Starting",
                "started": time.time(),
                "output": str(path),
                "checkpoint": self.cp.identity,
                "options": settings,
                "capture_job_id": capture_job_id,
            }
            thread = Thread(target=self._watch, args=(proc, record), daemon=True)
            self.active = (proc, record, thread)
            self.records[uid] = record
            try:
                thread.start()
            except Exception:
                _stop(proc)
                del self.records[uid]
                self.active = None
                raise
            if len(self.records) > LIMIT:
                del self.records[next(iter(self.records))]
            return record.copy()

    def _watch(self, proc, record):
        result = None
        last = "Worker exited without a result"
        try:
            with proc.stdout as pipe:
                for raw in iter(lambda: pipe.readline(16384), ""):
                    line = raw.strip()
                    if line.startswith("RESULT "):
                        data = json.loads(line[7:])
                        json.dumps(data, allow_nan=False)
                        if (
                            not isinstance(data, dict)
                            or not isinstance(data.get("artifacts"), list)
                            or data.get("kind") != record["kind"]
                        ):
                            raise ValueError("Invalid result")
                        result = data
                    elif line:
                        last = line[:240]
                        with self.lock:
                            record["progress"] = last
            proc.wait()
        except (
            ValueError,
            OSError,
            TypeError,
            RecursionError,
            subprocess.SubprocessError,
        ) as exc:
            result = None
            last = f"Worker protocol error: {type(exc).__name__}"
            _stop(proc)
        with self.lock:
            if record["status"] == "cancelling":
                record.update(status="cancelled", progress="Cancelled")
            elif proc.returncode == 0 and result is not None:
                record.update(status="completed", result=result, progress="Completed")
            else:
                record.update(status="failed", error=last, progress="Failed")
            record.update(finished=time.time(), exit_code=proc.returncode)
            self.active = None

    def status(self, job_id):
        with self.lock:
            return self._get(job_id).copy()

    def listing(self):
        with self.lock:
            return {
                "jobs": [
                    {k: v for k, v in r.items() if k not in ("result", "options")}
                    for r in reversed(self.records.values())
                ]
            }

    def cancel(self, job_id):
        with self.lock:
            record = self._get(job_id)
            if record["status"] not in ("running", "cancelling"):
                return record.copy()
            proc, _, thread = self.active
            stop = record["status"] == "running" and proc.poll() is None
            if stop:
                record["status"] = "cancelling"
        if stop:
            _stop(proc)
        thread.join(timeout=3)
        return self.status(job_id)

    def close(self):
        with self.lock:
            self.closed = True
            active = self.active
        if active:
            self.cancel(active[1]["job_id"])

    def register(self, server, read):
        @server.tool(annotations=read)
        def job_catalog() -> dict[str, object]:
            """List experiments, enabled kinds, defaults, resource needs and limits."""
            return self.catalog()

        @server.tool(
            annotations=ToolAnnotations(
                readOnlyHint=False,
                destructiveHint=False,
                idempotentHint=False,
                openWorldHint=False,
            )
        )
        def job_start(
            kind: Literal[
                "router",
                "scan",
                "functional",
                "contextual",
                "confirm",
                "reliability",
                "block_replay",
            ],
            options: dict | None = None,
            capture_job_id: str | None = None,
        ) -> dict[str, object]:
            """Start an approved local experiment. See job_catalog for options. Only functional accepts a completed contextual capture_job_id. Poll job_status; do not resubmit."""
            return self.start(kind, options, capture_job_id)

        @server.tool(annotations=read)
        def job_status(job_id: str) -> dict[str, object]:
            """Get progress, terminal state, compact results and relative artifact names."""
            return self.status(job_id)

        @server.tool(annotations=read)
        def job_list() -> dict[str, object]:
            """List up to 32 jobs in this server session, newest first."""
            return self.listing()

        @server.tool(
            annotations=ToolAnnotations(
                readOnlyHint=False,
                destructiveHint=True,
                idempotentHint=True,
                openWorldHint=False,
            )
        )
        def job_cancel(job_id: str) -> dict[str, object]:
            """Stop a worker. Partial output may remain; finished jobs are unchanged."""
            return self.cancel(job_id)
