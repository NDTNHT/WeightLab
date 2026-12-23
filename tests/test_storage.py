import hashlib
import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from weightlab.checkpoint import Checkpoint
from weightlab.storage import Region, Selection, compare_storage


def test_convolution_slice(tmp_path):
    kernel = np.arange(2 * 3 * 4 * 5, dtype="<f8").reshape(2, 3, 4, 5)
    kernel[1, 2, -1, -1] = 1.0000000000000002
    path = tmp_path / "cnn.safetensors"
    save_file({"conv.weight": kernel}, path)
    original = path.read_bytes()
    region = Region(name="conv.weight", bounds=[[1, 2], [1, 3], [1, 4], [3, 5]])
    selection = Selection(Checkpoint(tmp_path), region)
    r = selection.report(10, 2)
    assert r["shape"] == [1, 2, 3, 2]
    assert (
        r["storage_sha256"]
        == hashlib.sha256(kernel[1:, 1:, 1:, 3:].tobytes()).hexdigest()
    )
    assert r["finite_extrema"]["min"]["value"] == kernel[1, 2, 3, 4]
    assert r["next_offset"] is None
    for point in r["preview"]:
        offset = point["file_offset"]
        expected = kernel[tuple(point["coordinates"])]
        assert (
            original[offset : offset + 8]
            == bytes.fromhex(point["hex_bytes"])
            == expected.tobytes()
        )
        assert point["value"] == expected
    with pytest.raises(ValueError, match="offset"):
        selection.report(12, 1)
    assert original == path.read_bytes()


def test_scalar_integer_and_nonfinite(tmp_path):
    save_file(
        {
            "count": np.array(2**64 - 1, dtype=np.uint64),
            "bad": np.array([np.nan, np.inf, -np.inf], dtype=np.float32),
        },
        tmp_path / "data.safetensors",
    )
    cp = Checkpoint(tmp_path)
    point = Selection(cp, Region(name="count")).report(0, 1)["preview"][0]
    assert point["coordinates"] == []
    assert point["value"] == str(2**64 - 1)
    bad = Selection(cp, Region(name="bad")).report(0, 3)
    assert bad["finite"] == 0 and bad["finite_extrema"] == {}
    assert bad["nan"] == bad["positive_inf"] == bad["negative_inf"] == 1
    json.dumps(bad, allow_nan=False)


def test_storage_bits_and_offsets(tmp_path):
    a = np.array([0, 0x7FC00001, 0x7FC00001], dtype="<u4").view("<f4")
    b = np.array([1, 0x80000000, 0x7FC00002, 0x7FC00001], dtype="<u4").view("<f4")
    save_file({"a": a, "b": b, "ints": a.view("<u4")}, tmp_path / "data.safetensors")
    cp = Checkpoint(tmp_path)
    left = Selection(cp, Region(name="a"))
    right = Selection(cp, Region(name="b", bounds=[[1, 4]]))
    result = compare_storage(left, right, 1)
    assert result["changed_bytes"] == result["changed_elements"] == 2
    assert len(result["examples"]) == 1
    assert result["examples"][0]["right"]["coordinates"] == [1]
    assert result["examples"][0]["left"]["coordinates"] == [0]
    for other in ("b", "ints"):
        with pytest.raises(ValueError, match="matching"):
            compare_storage(left, Selection(cp, Region(name=other)), 1)
