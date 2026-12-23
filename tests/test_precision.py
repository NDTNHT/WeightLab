"""Mixed precision integration tests with real on-disk SafeTensors fixtures."""

import hashlib
import json

import ml_dtypes
import numpy as np
import pytest
from safetensors.numpy import save_file

from weightlab.checkpoint import Checkpoint
from weightlab.experiments import Edit, Lab, Limits, Matrix, transform
from weightlab.server import build


def invoke(session, tool, **kwargs):
    server, root = session
    kwargs.update(target_path=str(root), reference_path=str(root))
    with pytest.raises(StopIteration) as done:
        server.call_tool(tool, kwargs).send(None)
    result = done.value.value[1]
    json.dumps(result, allow_nan=False)
    return result


@pytest.mark.parametrize(
    "precision, dtype, scale, zp",
    [
        ("fp64", np.float64, None, 0),
        ("fp32", np.float32, None, 0),
        ("fp16", np.float16, None, 0),
        ("bf16", ml_dtypes.bfloat16, None, 0),
        ("fp8", ml_dtypes.float8_e4m3fn, 0.5, 0),
        ("fp8_e4m3", ml_dtypes.float8_e4m3fn, 0.125, 0),
        ("fp8_e5m2", ml_dtypes.float8_e5m2, 0.5, 0),
        ("int4", np.int8, 0.5, 0),
        ("int8", np.int8, 0.125, 0),
        ("uint8", np.uint8, 0.125, 128),
        ("int16", np.int16, 0.01, 0),
        ("int32", np.int32, 0.001, 0),
    ],
)
def test_precision_roundtrip(tmp_path, precision, dtype, scale, zp):
    a = np.array([[1.239, -2.714], [np.pi, 1 + 2**-40]], dtype=np.float64)
    path = tmp_path / "m.safetensors"
    save_file({"w": a}, path)
    before = path.read_bytes()
    db = tmp_path.parent / (tmp_path.name + ".db")
    server = (build(db=db), tmp_path)
    args = {
        "matrix": {"name": "w"},
        "edit": {"operation": "row", "index": 0, "factor": 0.89},
        "hypothesis": "round",
        "precision": precision,
        "scale": scale,
        "zero_point": zp,
        "limits": {"relative_norm": 1, "max_abs": 1, "changed": 2},
    }
    preview = invoke(server, "propose_patch", **args)
    assert preview["patch"] is None and not db.exists()
    saved = invoke(server, "propose_patch", **args, persist=True)
    assert preview["report"] == saved["report"]
    intended = a[0] * 0.89
    if "int" in precision:
        codes = (np.rint(intended / scale) + zp).astype(dtype)
    else:
        codes = (intended / (scale or 1)).astype(dtype)
    assert saved["report"]["code_sha256"] == hashlib.sha256(codes.tobytes()).hexdigest()
    a[0] = (codes.astype(float) - zp) * (scale or 1)
    lab = Lab(Checkpoint(tmp_path), db)
    m = Matrix(name="w", patch=saved["patch"])
    np.testing.assert_array_equal(lab.read(m), a)
    result = invoke((build(db=lab.db), tmp_path), "verify_patch", patch=m.patch)
    assert (
        result["storage_matches"]
        and result["original_matches"]
        and result["overlay_matches"]
    )
    shown = invoke(server, "tensor_preview", matrix=m.model_dump())
    assert shown["representation"] == saved["precision"]
    assert shown["values"] == a.flatten().tolist()
    assert path.read_bytes() == before


def test_integer_block_decode(tmp_path):
    x = np.arange(30, dtype="u1").reshape(2, 3, 5)
    scales = np.arange(1, 9, dtype="f4").reshape(2, 2, 2)
    save_file(
        {
            "w": x,
            "s": scales,
            "row": np.ones((2, 3), dtype="f4") * 0.5,
            "scalar": np.array(0.25, dtype="f4"),
        },
        tmp_path / "m.safetensors",
    )
    lab = Lab(Checkpoint(tmp_path), tmp_path / "db")
    server = (build(db=lab.db), tmp_path / "m.safetensors")
    sel = {
        "name": "w",
        "expert": 1,
        "rows": [1, 3],
        "cols": [2, 5],
        "decode": {"scale": "s", "zero_point": 24, "block_size": [2, 3]},
    }
    actual = invoke(server, "tensor_preview", matrix=sel)
    expected = (x[1, 1:, 2:].astype(float) - 24) * np.array([[5, 6, 6], [7, 8, 8]])
    assert actual["values"] == expected.flatten().tolist()
    assert (
        invoke(server, "tensor_preview", matrix=sel, raw=True)["values"]
        == x[1, 1:, 2:].flatten().tolist()
    )
    for decode, value in [
        ({"scale": "row", "block_size": [1, 5]}, 0.5),
        ({"scale": "scalar"}, 0.25),
        ({"scale": 1}, 1.0),
    ]:
        np.testing.assert_array_equal(
            lab.read(Matrix(**dict(sel, decode=decode))), x[1, 1:, 2:] * value
        )
    saved = invoke(
        server,
        "propose_patch",
        matrix=sel,
        edit={"operation": "scale", "factor": 0.9},
        hypothesis="int",
        limits={"relative_norm": 0.5, "max_abs": 10},
        precision="int8",
        persist=True,
    )
    assert invoke(server, "verify_patch", patch=saved["patch"])["overlay_matches"]
    with pytest.raises(ValueError, match="exact"):
        lab.read(Matrix(**dict(sel, decode={"scale": 1}), patch=saved["patch"]))


@pytest.mark.parametrize("dtype", ["i1", "u1", "i2", "u2", "i4", "u4"])
def test_explicit_integer(tmp_path, dtype):
    x = np.arange(6, dtype=dtype).reshape(2, 3)
    save_file({"w": x}, tmp_path / "m.safetensors")
    lab = Lab(Checkpoint(tmp_path), tmp_path / "db")
    np.testing.assert_array_equal(
        lab.read(Matrix(name="w", decode={"scale": 0.1, "zero_point": 2})),
        (x.astype(float) - 2) * 0.1,
    )
    with pytest.raises(ValueError, match="raw=True"):
        lab.read(Matrix(name="w"))
    for spec in (
        {"scale": -1},
        {"scale": 0},
        {"scale": 1, "zero_point": 2**35},
        {"scale": "missing"},
        {"scale": 1, "block_size": [1, 1]},
    ):
        with pytest.raises(ValueError):
            lab.read(Matrix(name="w", decode=spec))


def test_rounding_and_overflow():
    edit = Edit(operation="scale", factor=1.01)
    original = np.eye(2)
    y, r = transform(original, edit, Limits(changed=0), "fp8", 1)
    assert r["changed"] == 0 and r["rounded_back"] == 2
    np.testing.assert_array_equal(y, original)
    with pytest.raises(ValueError, match="exceeds"):
        transform(original, edit, Limits(max_abs=0.015), "int8", 0.06)
    for precision, scale in [("fp8", 0.0001), ("int8", 0.0001), ("int4", 0.01)]:
        with pytest.raises(ValueError, match="overflow"):
            transform(original, edit, Limits(), precision, scale)
    with pytest.raises(ValueError, match="overflow"):
        transform(original * 70000, edit, Limits(), "fp16")
    with pytest.raises(ValueError, match="scale"):
        transform(original, edit, Limits(), "fp16", 1)
    for precision in ("fp8", "fp8_e5m2", "int4", "int8", "int16", "int32"):
        _, r = transform(np.diag([1.0, -2.0]), edit, Limits(relative_norm=1), precision)
        assert r["scale"] > 0


def test_streaming_decode(tmp_path):
    from weightlab.precision import Decode
    from weightlab.streaming import iter_tiles

    x = np.arange(30, dtype="i1").reshape(2, 3, 5)
    s = np.arange(1, 9, dtype="f4").reshape(2, 2, 2)
    y = (x.astype(float) - 12) * s.repeat(2, 1).repeat(3, 2)[:, :3, :5]
    save_file({"w": x, "s": s, "ref": y}, tmp_path / "w.safetensors")
    cp = Checkpoint(tmp_path)
    server = (build(), tmp_path)
    spec = {"scale": "s", "block_size": [2, 3], "zero_point": 12}
    parts = [
        tile.flatten()
        for _, tile in iter_tiles(cp, "w", chunk_elements=3, decode=Decode(**spec))
    ]
    np.testing.assert_array_equal(np.concatenate(parts), y.flatten())
    stats = invoke(server, "tensor_statistics", name="w", decode=spec)
    assert (
        stats["mean"] == pytest.approx(y.mean()) and stats["value_dtype"] == "float64"
    )
    error = invoke(
        server,
        "quantization_error",
        name="w",
        expert=1,
        decode=spec,
        reference_name="ref",
        block_size=[2, 2],
    )
    assert error["global"]["rmse"] == 0
    spectrum = invoke(
        server, "randomized_spectrum", name="w", expert=1, decode=spec, k=2
    )
    np.testing.assert_allclose(
        spectrum["singular_values"], np.linalg.svd(y[1], compute_uv=False)[:2]
    )


def test_legacy_patch(tmp_path):
    save_file({"w": np.eye(2, dtype="f4")}, tmp_path / "w.safetensors")
    lab = Lab(Checkpoint(tmp_path), tmp_path / "db")
    m = Matrix(name="w")
    saved = lab.propose(
        m, Edit(operation="scale", factor=0.99), "legacy", Limits(), True
    )
    _, body = lab.record(saved["patch"])
    body["target"].pop("decode")
    key = lab.save("patch", body)
    assert lab.read(Matrix(name="w", patch=key))[0, 0] == np.float32(0.99)


@pytest.mark.parametrize(
    "fmt,dtype",
    [("F8_E4M3", ml_dtypes.float8_e4m3fn), ("F8_E5M2", ml_dtypes.float8_e5m2)],
)
def test_fp8_unscaled_input(tmp_path, fmt, dtype):
    x = np.array([[1, -2], [4, 8]], dtype=dtype)
    header = json.dumps(
        {"w": {"dtype": fmt, "shape": [2, 2], "data_offsets": [0, 4]}}
    ).encode()
    (tmp_path / "w.safetensors").write_bytes(
        len(header).to_bytes(8, "little") + header + x.tobytes()
    )
    lab = Lab(Checkpoint(tmp_path), tmp_path / "db")
    np.testing.assert_array_equal(
        lab.read(Matrix(name="w", decode={"scale": 0.125})), x.astype(float) * 0.125
    )
