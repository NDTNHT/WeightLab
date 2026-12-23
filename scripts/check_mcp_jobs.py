"""Smoke-test WeightLab jobs over MCP stdio with a local routed MoE checkpoint."""

import argparse
import asyncio
import os
import sys
import time
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

JOB_TOOLS = {"job_catalog", "job_start", "job_status", "job_cancel", "job_list"}


@asynccontextmanager
async def connect(root, work, *, jobs=False, gpu=False):
    args = [
        "-m",
        "weightlab.server",
        "--checkpoint",
        str(root),
        "--db",
        str(work / "lab.sqlite"),
    ]
    if jobs:
        args.extend(["--jobs-dir", str(work / "jobs")])
    if gpu:
        args.append("--gpu-jobs")
    params = StdioServerParameters(
        command=sys.executable,
        args=args,
        cwd=Path(__file__).resolve().parents[1],
        env={"PYTHONPATH": os.environ["PYTHONPATH"]}
        if gpu and "PYTHONPATH" in os.environ
        else None,
    )
    with (work / "server.log").open("a", encoding="utf-8") as log:
        async with (
            stdio_client(params, errlog=log) as streams,
            ClientSession(
                *streams, read_timeout_seconds=timedelta(seconds=60)
            ) as session,
        ):
            await session.initialize()
            names = {tool.name for tool in (await session.list_tools()).tools}
            if "checkpoint_summary" not in names:
                raise RuntimeError("WeightLab checkpoint tools missing")
            unexpected = JOB_TOOLS - names if jobs else JOB_TOOLS & names
            if unexpected:
                raise RuntimeError(
                    f"Unexpected job discovery (jobs={jobs}): {unexpected}"
                )
            yield session


async def call(session, name, **args):
    reply = await session.call_tool(name, args)
    if reply.isError or not isinstance(reply.structuredContent, dict):
        raise RuntimeError(f"{name}: {reply.content!r}"[:800])
    return reply.structuredContent


async def reject(session, name, **args):
    reply = await session.call_tool(name, args)
    if not reply.isError:
        raise RuntimeError(f"{name} unexpectedly accepted {args}")


async def run_job(session, kind, options, *, cancel=False):
    started = await call(session, "job_start", kind=kind, options=options)
    job_id = started["job_id"]
    if not job_id or started["status"] != "running":
        raise RuntimeError(f"Unexpected start: {started}")
    if cancel:
        await call(session, "job_cancel", job_id=job_id)
    start = time.monotonic()
    next_update = start
    while True:
        job = await call(session, "job_status", job_id=job_id)
        now = time.monotonic()
        if job["status"] != "running":
            break
        if now >= next_update:
            progress = str(job.get("progress", ""))[:150]
            print(f"{kind} {job_id} running {now - start:.0f}s {progress}", flush=True)
            next_update = now + 10
        if now - start > (3600 if kind == "contextual" else 120):
            await call(session, "job_cancel", job_id=job_id)
            raise TimeoutError(f"{kind} {job_id} timed out")
        await asyncio.sleep(2 if kind == "contextual" else 0.2)
    expected = "cancelled" if cancel else "completed"
    if job["status"] != expected:
        raise RuntimeError(f"Expected {expected}, got {job}"[:1000])
    detail = ""
    if not cancel:
        artifacts = job["result"]["artifacts"]
        if not isinstance(artifacts, list) or not artifacts:
            raise RuntimeError(f"{kind} returned no artifacts")
        detail = f", {len(artifacts)} artifacts"
    print(f"{kind} {job_id} {expected} in {now - start:.1f}s{detail}", flush=True)
    return job_id


async def check(root, work, gpu=False):
    if work.is_relative_to(root):
        raise ValueError("--work must be outside the checkpoint directory")
    work.mkdir(parents=True, exist_ok=True)
    async with connect(root, work) as session:
        await reject(session, "job_catalog")
    print("Default server: jobs disabled", flush=True)
    async with connect(root, work, jobs=True, gpu=gpu) as session:
        if not await call(session, "job_catalog"):
            raise RuntimeError("Empty job catalog")
        await reject(session, "job_status", job_id="0" * 32)
        await reject(session, "job_start", kind="router", options={"count": -1})
        if not gpu:
            await reject(session, "job_start", kind="contextual", options={})
        print("Job tools discovered; invalid requests rejected", flush=True)
        router = await run_job(session, "router", {"count": 4})
        cancelled = await run_job(session, "router", {"count": 4}, cancel=True)
        expected = {router: "completed", cancelled: "cancelled"}
        if gpu:
            contextual = await run_job(session, "contextual", {})
            expected[contextual] = "completed"
        jobs = (await call(session, "job_list"))["jobs"]
        states = {job["job_id"]: job["status"] for job in jobs}
        if not expected.items() <= states.items():
            raise RuntimeError(f"Expected {expected} in job_list, got {states}")
    print(f"PASS: {len(expected)} jobs verified; output: {work}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="routed MoE checkpoint"
    )
    parser.add_argument(
        "--work", type=Path, required=True, help="Output and database directory"
    )
    parser.add_argument(
        "--gpu", action="store_true", help="Also run contextual to completion"
    )
    args = parser.parse_args()
    asyncio.run(check(args.root.resolve(), args.work.resolve(), args.gpu))
