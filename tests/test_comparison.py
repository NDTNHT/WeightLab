"""Use the actual decoder with an in-memory shard in place of mmap."""

import json

import numpy as np
import pytest

from weightlab.checkpoint import Checkpoint, Tensor
from weightlab.comparison import (
    alignment_diagnostics,
    compare_layers,
    quantization_error,
)


def _checkpoint(arrays, dtypes=None, block=None):
    cp = Checkpoint.__new__(Checkpoint)
    cp.block = block
    cp.identity = "memory"
    cp.tensors = {
        name: Tensor(name, arr.shape, (dtypes or {}).get(name, "F32"), 0, arr.nbytes)
        for name, arr in arrays.items()
    }

    def read(tensor, selection):
        out = np.array(arrays[tensor.file][selection], copy=True)
        assert out.size <= 4_000_000
        return out

    cp._slice = read
    return cp


def test_compare_layers_pooled_and_paged():
    name = "model.layers.0."
    base = _checkpoint(
        {
            name + "a": np.ones((2, 3, 4)),
            name + "b": np.full(2, 2.0),
            "other.layers.0.a": np.zeros((1, 2)),
        }
    )
    ref = _checkpoint({key: np.zeros(t.shape) for key, t in base.tensors.items()})
    report = compare_layers(base, ref, query="LAYERS", limit=2)
    assert report["total"] == 3
    assert report["next_offset"] == 2
    assert report["status_counts"] == {"compared": 2}
    (pooled,) = report["layers"]
    assert pooled["layer"] == "model.layers.0"
    assert pooled["elements"] == 26
    assert pooled["rmse"] == pytest.approx(np.sqrt(32 / 26))
    assert pooled["relative_error"] is None
    assert report["largest_rmse"][0]["name"] == name + "b"
    last = compare_layers(base, ref, offset=2)
    assert last["next_offset"] is None
    assert last["layers"][0]["layer"] == "other.layers.0"
    json.dumps(report, allow_nan=False)
    page = compare_layers(base, ref, by_layer=True, limit=1)
    assert page["total"] == 2 and page["next_offset"] == 1
    assert page["tensors_scanned"] == 2 and page["items"] == []
    assert page["layers"] == report["layers"]
    assert page["layers"][0]["error_sum_squares"] == 32
    assert (
        compare_layers(base, ref, by_layer=True, offset=1)["layers"] == last["layers"]
    )


def test_mismatch_status_and_bounds():
    base = _checkpoint(
        {
            "x": np.zeros(1),
            "bad": np.array([np.nan]),
            "shape": np.zeros(4),
            "integer": np.ones(2),
        },
        {"integer": "I64"},
    )
    ref = _checkpoint(
        {
            "y": np.zeros(1),
            "bad": np.zeros(1),
            "shape": np.zeros(2),
            "integer": np.ones(2),
        }
    )
    out = compare_layers(base, ref)
    assert out["status_counts"] == {
        "missing_base": 1,
        "missing_reference": 1,
        "shape_mismatch": 1,
        "raw_only": 1,
        "unavailable": 1,
    }
    assert not out["layers"]
    json.dumps(out, allow_nan=False)
    for opts in ({"limit": 101}, {"offset": -1}, {"offset": True}):
        with pytest.raises(ValueError):
            compare_layers(base, ref, **opts)


def test_fp8_blocks_expert_partial_edges_and_custom_grid():
    x = np.ones((2, 5, 7), dtype=np.float32)
    scale = np.ones((2, 3, 3), dtype=np.float32)
    scale[1, 2, 2] = 9
    base = _checkpoint({"w": x, "w_scale_inv": scale}, {"w": "F8_E4M3"}, [2, 3])
    ref = _checkpoint({"orig": x})
    out = quantization_error(base, ref, "w", "orig", expert=1, top=1)
    assert out["blocks"] == 9
    assert out["global"]["rmse"] == pytest.approx(8 / np.sqrt(35))
    (worst,) = out["worst_blocks"]
    assert worst["bounds"] == [[1, 2], [4, 5], [6, 7]]
    assert worst["rmse"] == 8
    assert worst["relative_error"] == 8
    json.dumps(out, allow_nan=False)
    other = quantization_error(base, ref, "w", "orig", 1, [3, 4])
    assert other["global"] == out["global"]
    assert other["blocks"] == 4
    assert other["worst_blocks"][0]["block"] == [1, 1]
    with pytest.raises(ValueError, match="expert"):
        quantization_error(base, ref, "w", "orig")


def test_multiple_reads_large_matrix_and_page_ends():
    x = np.zeros((2001, 2001), dtype=np.float32)
    y = x.copy()
    x[-1, -1] = 1
    x[0, 0] = 2
    base = _checkpoint({"w": x})
    ref = _checkpoint({"w": y})
    out = quantization_error(base, ref, "w", block_size=[250, 250], top=2)
    assert out["blocks"] == 81
    assert [p["block"] for p in out["worst_blocks"]] == [[8, 8], [0, 0]]
    assert out["global"]["rmse"] == pytest.approx(np.sqrt(5 / x.size))
    assert compare_layers(base, ref)["items"][0]["rmse"] == out["global"]["rmse"]
    for grid in (None, [0, 4], [True, 2], [1], [5000, 5000]):
        with pytest.raises(ValueError):
            quantization_error(base, ref, "w", block_size=grid)


def test_alignment_candidates_and_ties():
    a = np.arange(4)[:, None] + np.eye(4) * 100
    b = a[[2, 1, 0, 3]]
    report = alignment_diagnostics(a, b)
    assert report["rows"]["possible_permutation"]
    assert report["rows"]["examples"][0]["candidate_index"] == 2
    assert alignment_diagnostics(a.T, b.T)["columns"]["possible_permutation"]
    for arr in (a, np.ones((3, 4)), np.zeros((3, 1))):
        assert not alignment_diagnostics(arr, arr)["possible_permutation"]
    with pytest.raises(ValueError):
        alignment_diagnostics(a, b[:2])
    json.dumps(report, allow_nan=False)
