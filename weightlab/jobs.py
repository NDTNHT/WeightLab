"""Supervise a local worker for one target using fixed experiment programs."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from threading import Lock, Thread
from uuid import uuid4

from .job_worker import PROBES, _Study, parse_options, study_fields

KINDS = {
    "router": "Phase 3: single main router on embeddings, not inference",
    "scan": "Phase 3B: all-layer projection and routing scan; reads all routed projections",
    "functional": "Phase 4: routed mixture on embeddings or contextual captures",
    "contextual": "Phase 5: decoder pilot with paired edits and input captures",
    "confirm": "Phase 6: decoder sweep and held-out confirmation (long running)",
    "reliability": "Phase 7: answer rotations, calibration, direct answers and layer interventions",
    "block_replay": "Temporarily edit one text decoder block. Replay all later blocks and compare A-D scores. Use a relative parameter name or operation=residual.",
}
FORWARD = {"contextual", "confirm", "reliability", "block_replay"}
LIMIT = 32


def _worker(cp, output, settings, capture):
    args = [
        sys.executable,
        "-B",
        "-u",
        "-m",
        "weightlab.job_worker",
        str(cp.path),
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


def unsupported(reason, *missing):
    return {
        "supported": False,
        "unsupported_reason": reason,
        "missing_requirements": list(missing) or [reason],
    }


class Jobs:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.lock = Lock()
        self.closed = False
        self.active = None
        self.records = {}

    def _capability(self, cp, kind):
        entry = {"description": KINDS[kind], "defaults": {}, "required": []}
        try:
            if kind in FORWARD:
                from .adapters import adapter, runtime_requirements
                from .block_replay import replay_catalog

                if getattr(cp, "single_file", False):
                    raise ValueError(
                        "Forward studies require a checkpoint directory with config.json and tokenizer"
                    )
                if kind == "block_replay":
                    entry.update(replay_catalog(cp, KINDS[kind]))
                    entry["required"] = entry["options"]["required"]
                backend, stack, depth = adapter(cp)
                entry.update(backend=backend, stack=stack, decoder_blocks=depth)
                if kind != "block_replay":
                    fields = study_fields(kind, backend)
                    schema = _Study.model_json_schema()["properties"]
                    entry["options"] = {k: schema[k] for k in sorted(fields)}
                    entry["required"] = ["layer", "factor"]
                    if backend == "qwen4_stream":
                        entry["required"].append("expert")
                missing = runtime_requirements(cp, backend)
                if missing:
                    return {
                        **entry,
                        "enabled": False,
                        **unsupported(
                            "Missing runtime requirements: " + ", ".join(missing),
                            *missing,
                        ),
                    }
            else:
                from .expert_scan import (
                    layout,
                    router_layers,
                    router_names,
                    routing_top_k,
                )

                schema = PROBES[kind].model_json_schema()
                entry["required"] = [k for k in schema["required"] if k != "kind"]
                entry["options"] = {
                    k: v for k, v in schema["properties"].items() if k != "kind"
                }
                entry["defaults"] = {
                    k: v["default"]
                    for k, v in entry["options"].items()
                    if v.get("default") is not None
                }
                entry["routed_layers"] = list(router_layers(cp))
                embedding, prefix = router_names(cp)
                if not entry["routed_layers"] or embedding not in cp.tensors:
                    raise ValueError("Missing router weights or token embeddings")
                table = cp.tensors[embedding]
                valid = []
                for index in entry["routed_layers"]:
                    gate = cp.tensors[prefix.format(index) + "gate.weight"]
                    if (
                        len(table.shape) == len(gate.shape) == 2
                        and gate.shape[1] == table.shape[1]
                        and gate.shape[0] > 1
                        and all(
                            t.dtype in {"BF16", "F16", "F32", "F64"}
                            for t in (gate, table)
                        )
                    ):
                        valid.append(index)
                if not valid:
                    raise ValueError(
                        "Expected aligned floating-point router and embedding matrices"
                    )
                entry["routed_layers"] = valid
                try:
                    entry["defaults"]["top_k"] = routing_top_k(cp)
                except (ValueError, TypeError):
                    entry["required"].append("top_k")
                if kind != "router":
                    layout(cp, top_k=entry["defaults"].get("top_k", 1))
        except (
            ValueError,
            TypeError,
            AttributeError,
            KeyError,
            IndexError,
            ImportError,
            OSError,
        ) as exc:
            return {**entry, "enabled": False, **unsupported(str(exc))}
        return {**entry, "enabled": True, "supported": True}

    def catalog(self, cp):
        return {
            "experiments": {k: self._capability(cp, k) for k in KINDS},
            "checkpoint": cp.identity,
            "concurrency": 1,
            "retained_jobs": LIMIT,
            "scope": "One server session. Fixed programs only. Output persists locally.",
        }

    def _get(self, job_id):
        if job_id not in self.records:
            raise ValueError("Unknown or expired job ID")
        return self.records[job_id]

    def start(self, cp, kind, options=None, capture_job_id=None, *, protected=()):
        if any(self.directory.is_relative_to(path) for path in (cp.path, *protected)):
            raise ValueError("Store jobs outside input paths")
        if kind not in KINDS:
            raise ValueError("Unknown experiment. Check job_catalog")
        if options is None:
            options = {}
        if not isinstance(options, dict) or "kind" in options:
            raise ValueError("Specify kind separately")
        if capture_job_id is not None and kind != "functional":
            raise ValueError("Only functional replay accepts captures")
        info = self._capability(cp, kind)
        if not info["supported"]:
            return unsupported(
                info["unsupported_reason"], *info["missing_requirements"]
            )
        missing = [name for name in info["required"] if options.get(name) is None]
        if missing:
            return unsupported(
                "Supply explicit experiment parameters: " + ", ".join(missing), *missing
            )
        try:
            settings = parse_options({"kind": kind, **options})
            if kind == "block_replay":
                from .block_replay import ReplayPlan

                ReplayPlan.model_validate(options).preflight(cp)
            elif kind in FORWARD:
                from .swift_settings import resolve

                backend = info["backend"]
                if options.keys() - study_fields(kind, backend):
                    raise ValueError("Unsupported option for this adapter")
                resolve(info["decoder_blocks"], backend, options, resolve_device=False)
            else:
                from .expert_scan import layout

                if kind != "router":
                    layout(cp, top_k=settings["top_k"])
                layers = settings.get(
                    "layers", [settings["layer"]] if "layer" in settings else []
                )
                if any(index not in info["routed_layers"] for index in layers):
                    return unsupported(
                        "Layer has no supported router", "routed layer indices"
                    )
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            return unsupported(str(exc)[:300])
        with self.lock:
            if self.closed or self.active:
                raise ValueError("Server closed or experiment already running")
            capture = None
            if capture_job_id is not None:
                prev = self._get(capture_job_id)
                if (
                    prev["target_path"] != str(cp.path)
                    or prev["checkpoint"] != cp.identity
                    or prev["kind"] != "contextual"
                    or prev["status"] != "completed"
                ):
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
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            uid = uuid4().hex
            path = self.directory / uid
            proc = _worker(cp, path, settings, capture)
            record = {
                "job_id": uid,
                "target_path": str(cp.path),
                "kind": kind,
                "status": "running",
                "progress": "Starting",
                "started": time.time(),
                "output": str(path),
                "checkpoint": cp.identity,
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
        failure = None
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
                    elif line.startswith("UNSUPPORTED "):
                        data = json.loads(line[12:])
                        if (
                            not isinstance(data, dict)
                            or not isinstance(data.get("unsupported_reason"), str)
                            or not isinstance(data.get("missing_requirements"), list)
                        ):
                            raise ValueError("Invalid failure payload")
                        failure = unsupported(
                            data["unsupported_reason"], *data["missing_requirements"]
                        )
                        last = failure["unsupported_reason"]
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
                record.update(
                    status="failed",
                    error=last,
                    progress="Failed",
                    **(failure or unsupported(last)),
                )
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
