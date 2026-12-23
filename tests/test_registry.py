import asyncio
import sys

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from weightlab.demo import create
from weightlab.registry import registry_server


def test_registry_stdio(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second model"
    create(first)
    create(second)
    (second / "config.json").write_text("{}")
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            *(["-I"] if sys.flags.isolated else []),
            "-m",
            "weightlab.server",
            "--checkpoint",
            str(first),
            "--model",
            f"two={second}",
            "--captures",
            str(first),
            "--jobs-dir",
            str(tmp_path / "jobs"),
            "--db",
            str(tmp_path / "db"),
            "--evaluation",
        ],
    )

    async def exercise():
        async with stdio_client(params) as streams, ClientSession(*streams) as session:
            await session.initialize()
            names = {t.name for t in (await session.list_tools()).tools}
            assert {
                "model_list",
                "model_select",
                "checkpoint_summary",
                "job_catalog",
                "save_manifest",
            } <= names

            async def invoke(tool, **kw):
                result = await session.call_tool(tool, kw)
                assert not result.isError, result.content
                return result.structuredContent

            first_info = await invoke("model_list")
            assert first_info["active"] == "default" and first_info["models"] == [
                "default",
                "two",
            ]
            assert (await invoke("checkpoint_summary"))["captures"]
            await invoke(
                "save_evidence", level="storage", question="first", results={"x": 1}
            )
            assert (
                await session.call_tool("model_select", {"name": str(second)})
            ).isError
            assert (await invoke("model_list")) == first_info
            selected = await invoke("model_select", name="two", reference="default")
            assert (
                selected["reference_identity"]
                == first_info["checkpoint"]
                != selected["checkpoint"]
            )
            assert (await invoke("checkpoint_summary"))["captures"] is None
            assert (await invoke("checkpoint_summary", source="reference"))[
                "tensors"
            ] == 4
            assert (await invoke("job_catalog"))["checkpoint"] == selected["checkpoint"]
            assert not (await invoke("search_evidence", query="first"))["records"]
            await invoke("model_select", name="default")
            assert (await invoke("search_evidence", query="first"))["records"]

    asyncio.run(exercise())


def test_independent_jobs_and_captures(tmp_path):
    path = tmp_path / "weights"
    create(path)
    s = registry_server(
        [f"a={path}", f"b={path}"],
        tmp_path / "records",
        jobs_dir=tmp_path / "runs",
        model_captures=[f"b={path}"],
    )
    first = s.manager
    first.active = object()
    with pytest.raises(ValueError, match="active job"):
        s._select("b", None)
    first.active = None
    first.records["finished"] = {"status": "completed"}
    db = s.lab.db
    s._select("b", None)
    assert first.closed and s.manager.directory != first.directory and s.lab.db != db
    assert not s.manager.records and s.selection()["captures"]
    s._select("a", None)
    assert "finished" in s.manager.records and not s.selection()["captures"]


def test_validate_before_open(tmp_path):
    first = tmp_path / "weights"
    create(first)
    other = tmp_path / "other"
    other.mkdir()
    models = [f"a={first}", f"b={other}"]
    db = tmp_path / "records"
    for bad in ("a", "unknown/path", ""):
        with pytest.raises(ValueError):
            registry_server([*models, f"{bad}={first}"], db)
    with pytest.raises(ValueError):
        registry_server(models, db, model_captures=[f"bad={other}"])
    with pytest.raises(ValueError):
        registry_server(models, other / "db")
    with pytest.raises(ValueError):
        registry_server(models, db, jobs_dir=other / "jobs")
    s = registry_server(models, db)
    with pytest.raises(ValueError):
        s._select("b", None)
    with pytest.raises(ValueError):
        s._select("a", "b")
    assert s.active == "a" and not list(other.iterdir())
