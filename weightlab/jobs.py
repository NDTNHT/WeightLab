"""Supervise a local worker for one target using fixed experiment programs."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from threading import Lock, Thread
from uuid import uuid4

from .intervention_plan import PLANS
from .job_worker import (
    JOB_BYTES,
    PLAN_BYTES,
    PROBES,
    PROGRESS_BYTES,
    ROW_BYTES,
    _Progress,
    _Study,
    parse_options,
    study_fields,
)

KINDS = {
    "router": "Phase 3: single main router on embeddings, not inference",
    "scan": "Phase 3B: all-layer projection and routing scan; reads all routed projections",
    "functional": "Phase 4: routed mixture on embeddings or contextual captures",
    "contextual": "Phase 5: decoder pilot with paired edits and input captures",
    "confirm": "Phase 6: decoder sweep and held-out confirmation (long running)",
    "reliability": "Phase 7: answer rotations, calibration, direct answers and layer interventions",
    "block_replay": "Temporarily edit one text decoder block. Replay all later blocks and compare A-D scores. Use a relative parameter name or operation=residual.",
    "activation_patch_replay": "Patch donor activations into recipient prompts at selected blocks, token positions and streams. Compare generated answers and controls.",
    "generate_with_interventions": "Greedily decode custom prompts over the full vocabulary with optional temporary activation and weight edits.",
    "execution_invariance_test": "Compare independent executions and locate the first divergent decoder block.",
}
FORWARD = {"contextual", "confirm", "reliability", "block_replay", *PLANS}
LIMIT = 32
SESSION_BYTES = 64 << 20


def _worker(cp, output, settings, capture):
    private = settings.get("kind") in PLANS
    args = [
        sys.executable,
        "-B",
        "-u",
        "-m",
        "weightlab.job_worker",
        str(cp.path),
        str(output),
        cp.identity,
        "-" if private else json.dumps(settings, allow_nan=False),
    ]
    if capture is not None:
        args.append(str(capture))
    return subprocess.Popen(
        args,
        cwd=Path(__file__).resolve().parent.parent,
        stdin=subprocess.PIPE if private else subprocess.DEVNULL,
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
        self.answers = {}
        self.retained_bytes = 0

    def _evict_oldest(self):
        uid = next(iter(self.records))
        del self.records[uid]
        self.retained_bytes -= sum(map(len, self.answers.pop(uid, ())))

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
                if kind in PLANS:
                    schema = PLANS[kind].model_json_schema()
                    entry.update(
                        options=schema,
                        required=schema.get("required", []),
                        block_range=[0, depth - 1],
                        result_paging="job_status offset and limit, one row by default",
                        stream_count=cp.config.get("text_config", cp.config).get(
                            "hc_count", 4
                        )
                        if backend == "qwen4_stream"
                        else 1,
                        components=["residual_stream", "attention"]
                        + (
                            ["shared_expert", "routed_expert", "recurrent_state"]
                            if backend == "qwen4_stream"
                            else []
                        ),
                        positions=[
                            "zero-based prompt token index",
                            "last",
                            "closing_parenthesis",
                        ],
                        limits={
                            "plan_bytes": PLAN_BYTES,
                            "row_bytes": ROW_BYTES,
                            "job_bytes": JOB_BYTES,
                        },
                    )
                elif kind != "block_replay":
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
            "retained_answer_bytes": SESSION_BYTES,
            "scope": "One server session. Oldest jobs expire at the count or answer byte limit. Intervention reports persist locally only when requested.",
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
        payload = None
        persist = True
        try:
            settings = parse_options({"kind": kind, **options})
            if kind in PLANS:
                plan = PLANS[kind].model_validate(options)
                plan.preflight(cp)
                persist = plan.persistent
                payload = json.dumps(settings, allow_nan=False, separators=(",", ":"))
                if len(payload) > PLAN_BYTES:
                    raise ValueError("Intervention plan too large. Split the dataset")
            elif kind == "block_replay":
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
            if persist:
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
                "output": str(path) if persist else None,
                "checkpoint": cp.identity,
                "options": settings if payload is None else {"persistent": persist},
                "capture_job_id": capture_job_id,
            }
            thread = Thread(
                target=self._watch, args=(proc, record, payload), daemon=True
            )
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
                self._evict_oldest()
            return record.copy()

    def _watch(self, proc, record, payload):
        private = payload is not None
        rows = []
        size = 0
        result = None
        failure = None
        last = "Worker exited without a result"
        try:
            if private:
                with proc.stdin as destination:
                    destination.write(payload)
            with proc.stdout as pipe:
                bound = ROW_BYTES + 6 if private else 16384
                for raw in iter(lambda: pipe.readline(bound), ""):
                    if len(raw) == bound and private:
                        raise ValueError("Oversized worker response")
                    line = raw.strip()
                    if private and line.startswith("PROGRESS "):
                        if (
                            result is not None
                            or failure is not None
                            or len(line) > PROGRESS_BYTES
                        ):
                            raise ValueError("Invalid progress frame")
                        detail = _Progress.parse_event(json.loads(line[9:]))
                        with self.lock:
                            record.update(
                                progress=detail.label(),
                                progress_detail=detail.model_dump(exclude_none=True),
                            )
                    elif private and line.startswith("ROW "):
                        row = line[4:].encode("ascii")
                        size += len(row)
                        if (
                            result is not None
                            or len(row) > ROW_BYTES
                            or size > JOB_BYTES
                            or len(rows) >= 65536
                        ):
                            raise ValueError("Invalid answer data")
                        decoded = json.loads(row)
                        if not isinstance(decoded, dict):
                            raise TypeError("Expected an answer object")
                        json.dumps(decoded, allow_nan=False)
                        rows.append(row)
                        with self.lock:
                            record["progress"] = f"Processed {len(rows)} rows"
                    elif line.startswith("RESULT "):
                        data = json.loads(line[7:])
                        json.dumps(data, allow_nan=False)
                        if (
                            not isinstance(data, dict)
                            or not isinstance(data.get("artifacts"), list)
                            or data.get("kind") != record["kind"]
                            or result is not None
                            or (
                                private
                                and (
                                    not rows
                                    or data.get("total") != len(rows)
                                    or len(line) > 12000
                                )
                            )
                        ):
                            raise ValueError("Invalid result")
                        result = data
                    elif line.startswith("UNSUPPORTED "):
                        data = json.loads(line[12:])
                        if (
                            not isinstance(data, dict)
                            or not isinstance(data.get("unsupported_reason"), str)
                            or not isinstance(data.get("missing_requirements"), list)
                            or (private and len(line) > 12000)
                        ):
                            raise ValueError("Invalid failure payload")
                        failure = unsupported(
                            data["unsupported_reason"], *data["missing_requirements"]
                        )
                        last = failure["unsupported_reason"]
                    elif line and not private:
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
            elif proc.returncode == 0 and result is not None and failure is None:
                if private:
                    while self.retained_bytes + size > SESSION_BYTES:
                        self._evict_oldest()
                    self.answers[record["job_id"]] = rows
                    self.retained_bytes += size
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

    def status(self, job_id, *, offset=0, limit=1):
        if (
            type(offset) is not int
            or offset < 0
            or type(limit) is not int
            or not 1 <= limit <= 32
        ):
            raise ValueError("Expected offset >= 0 and limit in [1, 32]")
        with self.lock:
            record = self._get(job_id).copy()
            rows = self.answers.get(job_id)
        if rows is not None:
            page = []
            size = 0
            for row in rows[offset : offset + limit]:
                size += len(row)
                if size > ROW_BYTES:
                    break
                page.append(json.loads(row))
            end = offset + len(page)
            record["result"] = {
                **record["result"],
                "rows": page,
                "offset": offset,
                "next_offset": end if end < len(rows) else None,
            }
        return record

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
