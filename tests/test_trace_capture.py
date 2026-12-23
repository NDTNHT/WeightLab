import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from safetensors.numpy import save_file

from weightlab import tracing
from weightlab.checkpoint import Checkpoint

DRIFT = "capture_representation_invariance"
LENS = "capture_layerwise_semantic_margin"
COMMON = {
    "blocks": [4, 9],
    "item_ids": ["q"],
    "clean": "trace.clean",
    "variant": "trace.variant",
}
MARGINS = {"clean_margins": [1], "variant_margins": [-1], "transformation": "rotation"}
OPTIONS = {
    "head": "trace.head",
    "correct": ["red"],
    "clean_order": [["red", "blue"]],
    "variant_order": [["blue", "red"]],
    "normalization": "rmsnorm",
}


def capture(root, **extra):
    data = {
        "trace.clean": np.array([[[3.0, 1.0]], [[3.0, 1.0]]], dtype=np.float16),
        "trace.variant": np.array([[[1.0, 3.0]], [[3.0, 1.0]]], dtype=np.float32),
        "trace.head": np.eye(2),
    }
    save_file(data | extra, root / "traces.safetensors")
    return Checkpoint(root)


def server(cp):
    mcp = FastMCP("trace-test")
    import inspect
    from functools import partial, update_wrapper
    from types import SimpleNamespace

    for fn in (
        tracing.capture_layerwise_semantic_margin,
        tracing.capture_representation_invariance,
    ):
        bound = partial(fn, SimpleNamespace(captures=cp))
        bound.__signature__ = inspect.signature(bound)
        update_wrapper(bound, fn)
        mcp.add_tool(bound, annotations=ToolAnnotations(readOnlyHint=True))
    return mcp


def complete_local(coroutine):
    with pytest.raises(StopIteration) as finished:
        coroutine.send(None)
    return finished.value.value


def invoke(mcp, name, arguments):
    _, report = complete_local(mcp.call_tool(name, arguments))
    json.dumps(report, allow_nan=False)
    return report


def test_capture_examples(tmp_path):
    cp = capture(tmp_path)
    mcp = server(cp)
    guide = (
        Path(__file__).parents[1]
        / "skills/neural-weight-analysis/references/tracing.md"
    )
    examples = re.findall(
        r"```jsonc\s+(.*?)```", guide.read_text(encoding="utf-8"), re.DOTALL
    )
    assert len(examples) == 2
    for example in examples:
        ((name, args),) = json.loads(example).items()
        report = invoke(mcp, name, args)
        assert report.pop("capture_checkpoint") == cp.identity
        source = report.pop("provenance")
        assert set(source) == (
            {"clean", "variant", "head"} if name == LENS else {"clean", "variant"}
        )
        for role, info in source.items():
            raw = cp.region(args[role])
            assert info == {
                "name": args[role],
                "file": "traces.safetensors",
                "dtype": cp.tensors[args[role]].dtype,
                "shape": list(raw.shape),
                "sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
            }
            args[role] = raw.tolist()
        assert report == getattr(tracing, name.removeprefix("capture_"))(**args)


def test_unchanged_registration_without_captures():
    mcp = server(None)
    entries = complete_local(mcp.list_tools())
    assert {t.name for t in entries} == {DRIFT, LENS}
    assert all(t.annotations.readOnlyHint for t in entries)
    for name, args in [(DRIFT, MARGINS), (LENS, OPTIONS)]:
        with pytest.raises(ToolError, match="captures_path"):
            invoke(mcp, name, COMMON | args)


def test_math_parity(tmp_path):
    rng = np.random.default_rng(18)
    data = {
        key: rng.normal(size=shape).astype(np.float32)
        for key, shape in [("x", (2, 4, 5)), ("y", (2, 4, 5)), ("head", (3, 5))]
    }
    cp = capture(tmp_path, **data)
    common = {"blocks": [1, 5], "item_ids": list("abcd"), "clean": "x", "variant": "y"}
    lens = {
        "head": "head",
        "correct": ["a"] * 4,
        "clean_order": [list("abc")] * 4,
        "variant_order": [list("bca")] * 4,
        "normalization": "layernorm",
        "epsilon": 0.01,
        "norm_weight": [1, 1, 1, 2, 2],
        "norm_bias": [1, 0, 0, 1, 1],
        "head_bias": [0, 1, 2],
    }
    margins = {
        "clean_margins": [1, 2, 3, 4],
        "variant_margins": [0, 2, 1, -1],
        "transformation": "rename",
    }
    for name, kwargs in [(LENS, lens), (DRIFT, margins)]:
        args = common | kwargs
        report = invoke(server(cp), name, args)
        report.pop("capture_checkpoint")
        for role in report.pop("provenance"):
            args[role] = data[args[role]].tolist()
        assert report == getattr(tracing, name.removeprefix("capture_"))(**args)


def test_reject_before_payload_read(tmp_path, monkeypatch):
    cp = capture(
        tmp_path,
        large=np.zeros((2, 1000, 1001), np.float16),
        wide=np.zeros((2, 1, 32769)),
        codes=np.ones((2, 1, 2), np.int32),
        bad_head=np.eye(3),
    )
    monkeypatch.setattr(
        cp, "region", lambda *args: pytest.fail("unexpected payload read")
    )
    mcp = server(cp)
    for bad in [
        {"clean": "../trace.clean"},
        {"clean": "missing"},
        {"variant": "codes"},
        {"variant": "trace.head"},
        {"head": "bad_head"},
        {"blocks": [4, 4]},
        {"clean": "wide", "variant": "wide"},
        {"correct": ["other"]},
        {"norm_bias": [1]},
        {"head_bias": [1]},
        {"clean_order": [["red", "red"]]},
    ]:
        with pytest.raises(ToolError):
            invoke(mcp, LENS, COMMON | OPTIONS | bad)
    with pytest.raises(ToolError, match="2 million"):
        invoke(
            mcp,
            DRIFT,
            COMMON
            | MARGINS
            | {
                "clean": "large",
                "variant": "large",
                "item_ids": [str(i) for i in range(1000)],
            },
        )
    with pytest.raises(ToolError, match="one final"):
        invoke(mcp, DRIFT, COMMON | MARGINS | {"clean_margins": [0, 1]})


def test_invalid_values_before_analysis(tmp_path, monkeypatch):
    cp = capture(
        tmp_path,
        bad=np.full((2, 1, 2), np.nan),
        huge=np.full((2, 1, 2), 1e31),
        inf=np.full((2, 2), np.inf),
    )
    monkeypatch.setattr(
        tracing, "_margin", lambda *args: pytest.fail("unexpected projection")
    )
    for role, name in [("clean", "bad"), ("variant", "huge"), ("head", "inf")]:
        with pytest.raises(ToolError, match="finite"):
            invoke(server(cp), LENS, COMMON | OPTIONS | {role: name})


def test_modified_shard_rejected(tmp_path):
    cp = capture(tmp_path)
    with (tmp_path / "traces.safetensors").open("ab") as file:
        file.write(b"x")
    with pytest.raises(ToolError, match="changed"):
        invoke(server(cp), DRIFT, COMMON | MARGINS)
