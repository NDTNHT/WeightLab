import hashlib
import json
import os
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest
from safetensors.numpy import save_file

from weightlab.checkpoint import Checkpoint


def test_isolated_file(tmp_path):
    target = tmp_path / "bare weights.safetensors"
    values = np.arange(6, dtype="f").reshape(2, 3)
    save_file({"unfamiliar.kernel": values}, target)
    (tmp_path / "config.json").write_text("invalid")
    (tmp_path / "model.safetensors.index.json").write_text("invalid")
    (tmp_path / "broken.safetensors").write_bytes(b"bad")
    cp = Checkpoint(target)
    assert cp.single_file and cp.path == target.resolve()
    assert cp.root == tmp_path.resolve() and cp.config == {}
    assert cp.summary()["model_type"] is None
    assert cp.inventory()["total"] == 1
    np.testing.assert_array_equal(cp.read("unfamiliar.kernel"), values)
    digest = cp.content_digest()
    assert digest["files"] == 1
    assert digest["content_sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    sibling = tmp_path / "another.safetensors"
    sibling.write_bytes(target.read_bytes())
    assert (
        Checkpoint(sibling).content_digest()["content_sha256"]
        == digest["content_sha256"]
    )
    assert cp.content_digest() == digest
    target.write_bytes(b"")
    with pytest.raises(ValueError, match="changed"):
        cp.content_digest()
    with pytest.raises(ValueError, match="changed"):
        cp.read("unfamiliar.kernel")


def test_reject_invalid_file_target(tmp_path):
    target = tmp_path / "weights.pt"
    save_file({"bias": np.ones(1)}, target)
    with pytest.raises(ValueError, match="safetensors"):
        Checkpoint(target)
    broken = tmp_path / "bad.safetensors"
    broken.write_bytes((2**60).to_bytes(8, "little"))
    with pytest.raises(ValueError, match="header"):
        Checkpoint(broken)


def test_reject_file_link(tmp_path):
    target = tmp_path / "weights.safetensors"
    save_file({"x": np.ones(1)}, target)
    link = tmp_path / "link.safetensors"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("File symlinks unavailable")
    with pytest.raises(ValueError, match="link"):
        Checkpoint(link)


def test_f64_and_content_identity(tmp_path):
    path = tmp_path / "m.safetensors"
    values = np.array([[1 + 2**-40, -1.0]])
    save_file({"x": values}, path)
    cp = Checkpoint(tmp_path)
    np.testing.assert_array_equal(cp.read("x"), values, strict=True)
    digest = cp.content_digest()["content_sha256"]
    stamp = path.stat()
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns - 2_000_000_000))
    assert Checkpoint(tmp_path).content_digest()["content_sha256"] == digest
    values[0, 0] = 1
    save_file({"x": values}, path)
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    other = Checkpoint(tmp_path)
    assert other.identity == cp.identity
    assert other.content_digest()["content_sha256"] != digest
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="Metadata"):
        other.content_digest()


def _write(path: Path, header: dict, payload: bytes):
    data = json.dumps(header).encode()
    data += b" " * (-len(data) % 8)
    path.write_bytes(len(data).to_bytes(8, "little") + data + payload)


def test_shards(tmp_path):
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    b = np.arange(5, dtype=np.float16)
    key = "model.layers.1.mlp.experts.gate_up_proj"
    save_file({key: a}, tmp_path / "a.safetensors")
    save_file({"bias": b}, tmp_path / "b.safetensors")
    index = {"weight_map": {key: "a.safetensors", "bias": "b.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    cp = Checkpoint(tmp_path)
    assert cp.summary()["tensor_bytes"] == a.nbytes + b.nbytes
    assert cp.summary()["dtype_elements"] == {"F32": a.size, "F16": b.size}
    assert cp.summary()["dtype_bytes"] == {"F32": a.nbytes, "F16": b.nbytes}
    assert cp.identity == Checkpoint(tmp_path).identity
    assert cp.inventory(limit=1)["next_offset"] == 1
    item = cp.inventory("EXPERTS")["items"][0]
    assert item["role"] == "routed_expert" and item["layer"] == 1
    assert item["shape"] == [2, 3, 4]
    assert item["rank"] == 3 and item["elements"] == 24
    np.testing.assert_array_equal(cp.read(key, 1, [1, 3], [0, 2]), a[1, 1:, :2])
    np.testing.assert_array_equal(cp.read("bias", rows=[2, 4]), b[2:4])
    for invalid in (None, -1, 2, True):
        with pytest.raises(ValueError):
            cp.read(key, invalid)
    for bounds in ([1, 1], [0, 6], [-1, 3], [1], [1, 2.5]):
        with pytest.raises(ValueError):
            cp.read("bias", rows=bounds)
    with pytest.raises(ValueError):
        cp.read("bias", cols=[0, 1])
    (tmp_path / "b.safetensors").write_bytes(b"")
    with pytest.raises(ValueError, match="changed"):
        cp.read("bias")


def test_block_fp8(tmp_path):
    x = np.arange(30).reshape(2, 3, 5).astype(ml_dtypes.float8_e4m3fn)
    inv = np.arange(1, 9).reshape(2, 2, 2).astype(np.float32)
    key = "layer.weight"
    _write(
        tmp_path / "m.safetensors",
        {
            key: {"dtype": "F8_E4M3", "shape": list(x.shape), "data_offsets": [0, 30]},
            key + "_scale_inv": {
                "dtype": "F32",
                "shape": list(inv.shape),
                "data_offsets": [30, 62],
            },
        },
        x.tobytes() + inv.tobytes(),
    )
    cp = Checkpoint(tmp_path)
    np.testing.assert_array_equal(cp.read(key, 1, raw=True).view("u1"), x[1].view("u1"))
    with pytest.raises(ValueError, match="weight_block_size"):
        cp.read(key, 1)
    config = {"quantization_config": {"weight_block_size": [2, 3]}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    cp = Checkpoint(tmp_path)
    assert cp.region(key, [[1, 2], [1, 3], [2, 5]]).tobytes() == x[1:, 1:, 2:].tobytes()
    decoded = x[1].astype("f4") * inv[1].repeat(2, axis=0).repeat(3, axis=1)[:3, :5]
    np.testing.assert_array_equal(cp.read(key, 1, [1, 3], [2, 5]), decoded[1:, 2:])
    np.testing.assert_array_equal(cp.read(key, 1, [2, 3], [3, 5]), decoded[2:, 3:])


def test_bfloat16(tmp_path):
    x = np.array([1.25, 0, -1200], dtype=ml_dtypes.bfloat16)
    _write(
        tmp_path / "m.safetensors",
        {"x": {"dtype": "BF16", "shape": [3], "data_offsets": [0, 6]}},
        x.tobytes(),
    )
    cp = Checkpoint(tmp_path)
    assert cp.read("x").dtype == np.float32
    np.testing.assert_array_equal(cp.read("x"), x.astype("f4"))


@pytest.mark.parametrize(
    "filename", ["../x.safetensors", "C:x.safetensors", r"..\x.safetensors"]
)
def test_bad_paths(tmp_path, filename):
    index = {"weight_map": {"foo": filename}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="Unsafe"):
        Checkpoint(tmp_path)


def test_invalid_headers(tmp_path):
    path = tmp_path / "model.safetensors"
    path.write_bytes((2**60).to_bytes(8, "little"))
    with pytest.raises(ValueError, match="header"):
        Checkpoint(tmp_path)
    spec = {"shape": [1], "dtype": "F32", "data_offsets": [0, 4]}
    _write(path, {"x": spec, "y": spec}, b"12345678")
    with pytest.raises(ValueError, match="Overlapping"):
        Checkpoint(tmp_path)
    _write(path, {"x": spec}, b"12")
    with pytest.raises(ValueError, match="length"):
        Checkpoint(tmp_path)


def test_limit_and_raw_only(tmp_path):
    path = tmp_path / "model.safetensors"
    save_file({"x": np.zeros((2, 2_000_001), dtype="u1")}, path)
    cp = Checkpoint(tmp_path)
    with pytest.raises(ValueError, match="elements"):
        cp.read("x", raw=True)
    with pytest.raises(ValueError, match="raw=True"):
        cp.read("x", rows=[0, 1])
    assert cp.read("x", rows=[0, 1], raw=True).shape == (1, 2_000_001)
    with pytest.raises(ValueError, match="elements"):
        cp.region("x")
    assert cp.region("x", [[1, 2], [5, 7]]).shape == (1, 2)


def test_stored_regions(tmp_path):
    kernel = np.arange(120, dtype=np.int16).reshape(2, 3, 4, 5)
    bias = np.array([1, 2, 3], dtype=np.int16)
    path = tmp_path / "model.safetensors"
    save_file({"kernel": kernel, "bias": bias, "gain": np.array(1.25)}, path)
    cp = Checkpoint(tmp_path)
    assert cp.summary()["dtype_elements"] == {"I16": 123, "F64": 1}
    assert cp.region("gain", []).shape == ()
    assert cp.region("gain").item() == 1.25
    np.testing.assert_array_equal(cp.region("bias", [[1, 3]]), bias[1:])
    region = cp.region("kernel", [[0, 2], [1, 2], [2, 4], [1, 5]])
    np.testing.assert_array_equal(region, kernel[:, 1:2, 2:, 1:], strict=True)
    region.fill(0)
    np.testing.assert_array_equal(cp.region("kernel"), kernel)
    for bad in ([], [[0, 4]], [[-1, 1]], [[0, True]], [[1, 1]], [None]):
        with pytest.raises(ValueError):
            cp.region("bias", bad)
    with pytest.raises(ValueError, match="Unknown"):
        cp.region("missing")
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="changed"):
        cp.region("gain")
