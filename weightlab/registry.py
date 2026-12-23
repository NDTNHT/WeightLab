"""Operator-selected local roots. Only the active model's header inventory stays resident."""

import asyncio
import hashlib
import re
from contextlib import asynccontextmanager
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from .checkpoint import Checkpoint
from .experiments import Lab
from .jobs import Jobs
from .server import READ, SAVE, build


def _entries(entries):
    for entry in entries:
        name, sep, path = entry.partition("=")
        if (
            not sep
            or not path
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name)
        ):
            raise ValueError("Expected NAME=PATH with an alphanumeric name, '_' or '-'")
        yield name, Path(path)


def _root(path):
    path = Path(path).resolve(strict=True)
    if not path.is_dir():
        raise ValueError(f"Expected a checkpoint directory at {path}")
    return path


def _open(root):
    if root.resolve(strict=True) != root:
        raise ValueError("Registered directory was redirected")
    return Checkpoint(root)


class RegistryServer(FastMCP):
    """Delegate complete calls to a single immutable analysis context at a time."""

    def __init__(self, roots, db, captures, reference, *, evaluation, jobs_dir, gpu):
        self.roots = roots
        self.db = db
        self.default_reference = reference
        self.captures = captures
        self.evaluation = evaluation
        self.jobs_dir = jobs_dir
        self.gpu = gpu
        self.history = {}
        self.lock = asyncio.Lock()
        self.protected = (*roots.values(), *captures.values(), reference)
        self.active = None
        self.reference_name = None
        self.manager = None
        self._select(next(iter(roots)), None)

        @asynccontextmanager
        async def lifespan(_):
            try:
                yield {}
            finally:
                if self.manager:
                    self.manager.close()

        super().__init__(
            "weightlab",
            lifespan=lifespan,
            instructions=(
                "Call model_list first. Await model_select before using tools on another registered model. "
                "Selection applies to all following tools on this stdio session. "
                "Finish or cancel active jobs before switching. "
            )
            + self.analysis.instructions,
        )

        @self.tool(annotations=READ)
        def model_list() -> dict[str, object]:
            """List operator-registered model names, current selection and capture availability without loading inactive checkpoints."""
            return {
                "models": list(self.roots),
                "with_captures": list(self.captures),
                **self.selection(),
            }

        @self.tool(annotations=SAVE)
        def model_select(name: str, reference: str | None = None) -> dict[str, object]:
            """Activate a registered name for all subsequent calls in this session. Optional reference names another registered checkpoint. Omit for the operator's default reference. Finish jobs first."""
            self._select(name, reference)
            return self.selection()

    async def list_tools(self):
        return [*await super().list_tools(), *await self.analysis.list_tools()]

    async def call_tool(self, name, arguments):
        async with self.lock:
            if name in {"model_list", "model_select"}:
                return await super().call_tool(name, arguments)
            return await self.analysis.call_tool(name, arguments)

    def selection(self):
        return {
            "active": self.active,
            "checkpoint": self.lab.identity,
            "reference": self.reference_name,
            "reference_identity": getattr(
                self.lab.models["reference"], "identity", None
            ),
            "captures": self.active in self.captures,
        }

    def _select(self, name, reference):
        if name not in self.roots or (
            reference is not None and reference not in self.roots
        ):
            raise ValueError("Unknown registered model or reference. Call model_list.")
        if self.manager is not None and self.manager.active is not None:
            raise ValueError("Finish or cancel the active job before selecting a model")
        base = _open(self.roots[name])
        ref_path = self.roots[reference] if reference else self.default_reference
        ref = _open(ref_path) if ref_path else None
        captures = _open(self.captures[name]) if name in self.captures else None
        token = hashlib.sha256(name.encode()).hexdigest()[:20]
        db = (
            self.db
            if name == next(iter(self.roots))
            else self.db.with_name(f"{self.db.stem}-{token}{self.db.suffix}")
        )
        if db.resolve() != db or any(db.is_relative_to(p) for p in self.protected if p):
            raise ValueError("Store the database outside all registered inputs")
        lab = Lab(base, db, ref)
        manager = None
        if self.jobs_dir:
            identity, records = self.history.get(name, (base.identity, {}))
            if identity != base.identity:
                raise ValueError("Registered checkpoint changed. Restart the server.")
            directory = self.jobs_dir / token
            if directory.resolve() != directory:
                raise ValueError("Redirected job directory")
            manager = Jobs(base, directory, gpu=self.gpu, protected=self.protected)
            manager.records = records
        analysis = build(lab, captures, evaluation=self.evaluation, jobs=manager)
        if self.manager:
            self.manager.close()
        if manager:
            self.history[name] = (base.identity, manager.records)
        self.active = name
        self.reference_name = reference
        self.lab = lab
        self.manager = manager
        self.analysis = analysis


def registry_server(
    models,
    db,
    *,
    checkpoint=None,
    reference=None,
    captures=None,
    model_captures=(),
    evaluation=False,
    jobs_dir=None,
    gpu=False,
):
    roots = {"default": _root(checkpoint)} if checkpoint else {}
    for name, path in _entries(models):
        if name in roots:
            raise ValueError(f"Duplicate model name {name}")
        roots[name] = _root(path)
    if not roots:
        raise ValueError("Register at least one model")
    assigned = {next(iter(roots)): _root(captures)} if captures else {}
    for name, path in _entries(model_captures):
        if name not in roots or name in assigned:
            raise ValueError(f"Unknown or duplicate model capture assignment {name}")
        assigned[name] = _root(path)
    reference = _root(reference) if reference else None
    db = Path(db).resolve()
    jobs_dir = Path(jobs_dir).resolve() if jobs_dir else None
    for root in (*roots.values(), *assigned.values(), reference):
        if root and (
            db.is_relative_to(root) or jobs_dir and jobs_dir.is_relative_to(root)
        ):
            raise ValueError("Store database and jobs outside all registered inputs")
    return RegistryServer(
        roots,
        db,
        assigned,
        reference,
        evaluation=evaluation,
        jobs_dir=jobs_dir,
        gpu=gpu,
    )
