import json
from types import SimpleNamespace

import numpy as np
import pytest

from weightlab.checkpoint import MAX_ELEMENTS, Checkpoint
from weightlab.streaming import iter_tiles, tensor_statistics


def fixture(values, dtype="F32"):
    # Exercise the real slice validation/decoding without a filesystem.
    cp = Checkpoint.__new__(Checkpoint)
    cp.identity = "synthetic"
    cp.tensors = {"w": SimpleNamespace(shape=values.shape, dtype=dtype, file="model")}
    cp._slice = lambda t, selection: np.array(values[selection], copy=True)
    return cp


@pytest.mark.parametrize("shape", [(), (13,), (3, 14), (3, 5, 2), (4, 2, 3, 3)])
@pytest.mark.parametrize("raw", [True, False])
def test_tiling(shape, raw):
    values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    cp = fixture(values)
    chunks = []
    for bounds, a in iter_tiles(cp, "w", raw=raw, chunk_elements=7):
        assert a.shape == tuple(r - l for l, r in bounds)
        assert 1 <= a.size <= 7
        np.testing.assert_array_equal(a, values[tuple(slice(*b) for b in bounds)])
        chunks.append(a.ravel())
    np.testing.assert_array_equal(np.concatenate(chunks), values.ravel())
    report = tensor_statistics(cp, "w", raw=raw)
    assert report["min_index"] == [0] * len(shape)
    assert report["max_index"] == [d - 1 for d in shape]
    json.dumps(report, allow_nan=False)


def test_nonfinite_and_exact_quantiles():
    a = np.array([[np.nan, -3, 1, 0], [1, -np.inf, np.inf, 9]], np.float32)
    r = tensor_statistics(fixture(a), "w", bins=4, percentiles=[100, 0, 50, 25])
    assert (r["nan"], r["positive_inf"], r["negative_inf"]) == (1, 1, 1)
    assert (r["finite"], r["nonfinite"], r["zeros"]) == (5, 3, 1)
    assert r["min_index"] == [0, 1] and r["max_index"] == [1, 3]
    assert r["histogram"]["counts"] == [1, 3, 0, 1]
    assert [row["value"] for row in r["percentiles"]] == [9, -3, 1, 0]
    assert r["sampling"]["method"] == "exact"
    valid = a[np.isfinite(a)].astype(float)
    assert r["mean"] == pytest.approx(valid.mean())
    assert r["std"] == pytest.approx(valid.std())
    assert r["frobenius_norm"] == pytest.approx(np.linalg.norm(valid))
    assert r["l1_norm"] == pytest.approx(abs(valid).sum())
    a.fill(np.nan)
    r = tensor_statistics(fixture(a), "w")
    assert r["finite"] == 0 and r["histogram"] is r["mean"] is None
    json.dumps(r, allow_nan=False)


def test_raw_uint64_precision():
    u = 2**64 - 1
    cp = fixture(np.array([u, u - 1, u - 2], np.uint64), "U64")
    with pytest.raises(ValueError, match="raw"):
        tensor_statistics(cp, "w")
    r = tensor_statistics(cp, "w", raw=True, bins=3, percentiles=[50])
    assert r["max"] == str(u) and r["min"] == str(u - 2)
    assert r["percentiles"][0]["value"] == str(u - 1)
    assert r["histogram"]["counts"] == [1, 1, 1]
    assert r["std"] == pytest.approx(np.sqrt(2 / 3))
    assert r["histogram"]["edges"][-1] == str(2**64)
    json.dumps(r, allow_nan=False)


def test_f64_extremes_and_adjacent_values():
    high = np.finfo(float).max
    x = np.array([-high, high, 0.0], dtype=float)
    r = tensor_statistics(fixture(x, "F64"), "w", bins=4)
    assert r["frobenius_norm"] is None and r["l1_norm"] is None
    assert r["std"] == pytest.approx(high * np.sqrt(2 / 3))
    assert r["histogram"]["counts"] == [1, 0, 1, 1]
    json.dumps(r, allow_nan=False)
    x = np.array([1.0, np.nextafter(1.0, 2.0)])
    r = tensor_statistics(fixture(x, "F64"), "w")
    assert r["std"] == (x[1] - x[0]) / 2
    assert sum(r["histogram"]["counts"]) == 2


def test_above_selection_limit_and_sampling():
    a = np.arange(MAX_ELEMENTS + 3, dtype=np.float32)
    cp = fixture(a)
    r = tensor_statistics(cp, "w", bins=8, percentiles=[0, 50, 100])
    again = tensor_statistics(cp, "w", bins=8, percentiles=[0, 50, 100])
    assert r == again
    assert r["sampling"]["method"] == "uniform with replacement"
    assert r["sampling"]["sample_size"] == 65536
    assert r["sampling"]["cdf_error_bound_95"] < 0.006
    assert r["percentiles"][0]["value"] == 0
    assert r["percentiles"][-1]["value"] == a.size - 1
    assert r["percentiles"][1]["value"] / a.size == pytest.approx(0.5, abs=0.01)
    assert r["histogram"]["counts"] == np.histogram(a.astype(float), bins=8)[0].tolist()
    assert r["std"] == pytest.approx(a.std(dtype=float))
    assert r["mean"] == pytest.approx(a.mean(dtype=float))


def test_fp8_planes():
    a = np.ones((2, 3, 3), np.float32)
    cp = fixture(a, "F8_E4M3")
    cp.block = [2, 2]
    scale = np.arange(1, 9, dtype=np.float32).reshape(2, 2, 2)
    cp.tensors["w_scale_inv"] = SimpleNamespace(shape=scale.shape, dtype="F32")
    cp._slice = lambda t, s: (a if t.dtype == "F8_E4M3" else scale)[s].copy()
    r = tensor_statistics(cp, "w")
    assert r["max"] == 8 and r["max_index"] == [1, 2, 2]
    assert r["mean"] == pytest.approx(scale.repeat(2, 1).repeat(2, 2)[:, :3, :3].mean())
    assert tensor_statistics(cp, "w", raw=True)["max"] == 1


def test_guards_and_changed_input():
    cp = fixture(np.zeros(10, np.float32))
    for options in ({"percentiles": [np.nan]}, {"bins": 257}, {"percentiles": [-1]}):
        with pytest.raises(ValueError):
            tensor_statistics(cp, "w", **options)
    with pytest.raises(ValueError):
        list(iter_tiles(cp, "w", chunk_elements=MAX_ELEMENTS + 1))
    r = tensor_statistics(cp, "w", percentiles=[])
    assert r["std"] == 0 and r["histogram"]["counts"] == [10]
    chunks = iter([np.zeros(10), np.ones(10)])
    cp._slice = lambda t, s: next(chunks)
    with pytest.raises(ValueError, match="changed"):
        tensor_statistics(cp, "w")
