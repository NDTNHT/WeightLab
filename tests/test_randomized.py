import json
from types import SimpleNamespace

import numpy as np
import pytest

from weightlab.randomized import randomized_spectrum


class MatrixSource:
    identity = "synthetic"

    def __init__(self, shape, data=None):
        self.tensors = {"w": SimpleNamespace(shape=shape, dtype="F64")}
        self.data = data
        self.reads = 0

    def read(self, name, expert, rows, cols):
        self.reads += 1
        assert (rows[1] - rows[0]) * (cols[1] - cols[0]) <= 1024**2
        if self.data is None:
            return np.outer(np.arange(*rows) + 1.0, np.arange(*cols) + 1.0)
        data = self.data if expert is None else self.data[expert]
        return data[slice(*rows), slice(*cols)]


def test_large_tiled_rank_one():
    source = MatrixSource((2001, 2001))
    result = randomized_spectrum(source, "w", k=1, oversampling=2, iterations=1)
    expected = float(np.sum(np.arange(1, 2002, dtype=float) ** 2))
    assert result["singular_values"] == pytest.approx([expected])
    assert result["frobenius_norm"] == pytest.approx(expected)
    assert result["captured_energy_fraction"] == pytest.approx(1.0)
    assert result["matrix_passes"] == 4
    assert source.reads == 16
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("shape", [(2, 33, 8), (2, 8, 33)])
def test_expert_spectrum(shape):
    a = np.random.default_rng(1).normal(size=shape)
    source = MatrixSource(shape, a)
    result = randomized_spectrum(source, "w", 1, k=3, seed=7, oversampling=6)
    s = np.linalg.svd(a[1], compute_uv=False)
    np.testing.assert_allclose(result["singular_values"], s[:3])
    assert result["cutoff"]["gap"] == pytest.approx(s[2] - s[3])
    assert result["residual_energy_fraction"] == pytest.approx(
        np.sum(s[3:] ** 2) / np.sum(s**2)
    )
    assert result == randomized_spectrum(source, "w", 1, k=3, seed=7, oversampling=6)
    with pytest.raises(ValueError, match="expert"):
        randomized_spectrum(source, "w")


def test_zero_and_missing_gap():
    source = MatrixSource((3, 3), np.zeros((3, 3)))
    result = randomized_spectrum(source, "w")
    assert result["matrix_passes"] == 1
    assert result["captured_energy_fraction"] is None
    assert result["singular_values"] == [0.0] * 3
    source.data = np.eye(3)
    result = randomized_spectrum(source, "w", k=1, oversampling=0)
    assert result["cutoff"]["status"] == "next_value_unavailable"
    assert randomized_spectrum(source, "w", k=1)["cutoff"]["near_tie"]
    source.data[0, 1] = np.inf
    with pytest.raises(ValueError, match="Nonfinite"):
        randomized_spectrum(source, "w")


def test_reject_unsafe_request_before_read():
    source = MatrixSource((1_000_000, 256))
    for kwargs in (
        {"seed": -1},
        {"iterations": 6},
        {"k": True},
        {"oversampling": 65},
        {},
    ):
        with pytest.raises(ValueError):
            randomized_spectrum(source, "w", **kwargs)
    assert source.reads == 0


def test_approximate_projection_with_known_decay():
    rng = np.random.default_rng(6)
    u = np.linalg.qr(rng.normal(size=(120, 60)))[0]
    v = np.linalg.qr(rng.normal(size=(60, 60)))[0]
    s = np.geomspace(1.0, 1e-8, 60)
    a = (u * s) @ v.T
    source = MatrixSource(a.shape, a)
    result = randomized_spectrum(source, "w", k=5, seed=17, oversampling=6)
    assert result["sketch_width"] == 11
    assert result["singular_values"] == pytest.approx(s[:5], rel=1e-4)
    assert result["captured_energy_fraction"] == pytest.approx(
        np.sum(s[:5] ** 2) / np.sum(s**2), rel=1e-4
    )
