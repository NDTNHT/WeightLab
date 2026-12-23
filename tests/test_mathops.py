import json

import numpy as np
import pytest

from weightlab.mathops import compare, replay, spectrum, stats


def test_stats():
    a = np.array([[0.0, 4.0], [-3.0, 0.0]])
    report = stats(a)
    assert report["max_abs_index"] == [0, 1]
    assert report["frobenius_norm"] == 5
    assert report["median_abs"] == 1.5
    assert report["row_norms"]["largest_indices"] == [0, 1]
    assert report["column_norms"]["largest_indices"] == [1, 0]
    assert report["zero_fraction"] == 0.5
    assert stats([1.0, 1.0])["skewness"] is None
    assert stats([np.nan, np.inf])["nonfinite"] == 2


def test_spectrum():
    report = spectrum(np.diag([4, 3]), k=1)
    assert report["condition_number"] == pytest.approx(4 / 3)
    assert report["stable_rank"] == pytest.approx(25 / 16)
    assert report["components_for_energy"]["90"] == 2
    assert report["tail_energy_fraction"] == pytest.approx(9 / 25)
    assert spectrum(np.eye(4))["effective_rank"] == pytest.approx(4)
    assert spectrum(np.diag([1, 0]))["condition_number"] is None


def test_compare():
    a = np.array([[2, 0, 0], [0, 1, 0]])
    b = np.array([[0, 2, 0], [1, 0, 0]])
    report = compare(a, b, k=1, inputs=[[1, 1, 0]])
    assert report["weights"]["cosine"] == 0
    assert report["outputs"]["relative_error"] == 0
    assert report["input_subspace"]["principal_angles_degrees"] == pytest.approx([90])
    assert report["output_subspace"]["mean_squared_cosine"] == pytest.approx(1)
    assert report["singular_values"]["relative_error"] == 0


def test_replay_aligned_patch():
    gate = np.eye(2)
    x = [[1, 2], [0, 1]]
    donor = [[-1, 0], [1, 3]]
    report = replay(gate, gate, gate, x, 0, 2, donor)
    assert report["output_preview"] == pytest.approx(
        [2 / (1 + np.exp(1)), 4 / (1 + np.exp(-2))]
    )
    assert report["matched_random_control"]["outputs"][
        "frobenius_distance"
    ] == pytest.approx(report["outputs"]["frobenius_distance"])
    assert replay(gate, gate, gate, x, 1, 0)["output_preview"][1] == 0
    assert replay(gate, gate, gate, x, factor=0)["edited_output_norm"] == 0
    assert replay(gate, gate, gate, [[-1000, 1]])["outputs"]["relative_error"] == 0
    np.testing.assert_equal(gate, np.eye(2))


def test_zero_safe():
    a = np.zeros((2, 2))
    for report in (stats(a), spectrum(a), compare(a, a), replay(a, a, a, a)):
        json.dumps(report, allow_nan=False)
    assert compare(a, a)["weights"]["cosine"] is None
    assert spectrum(a)["effective_rank"] == 0


def test_input_guards():
    a = np.eye(2)
    for invalid in (
        lambda: compare(a, a.T[:1]),
        lambda: compare(a, a, inputs=[1]),
        lambda: stats([]),
        lambda: spectrum(a, 0),
        lambda: spectrum([[np.inf]]),
        lambda: replay(a, a, a, a, -1),
        lambda: replay(a, a, a, a, factor=np.nan),
        lambda: replay(a, a, a, a, 0, other_inputs=[[1, 0]]),
        lambda: replay(a, a, a, a, other_inputs=a),
        lambda: replay(a, a, a.T[:1], a),
    ):
        with pytest.raises(ValueError):
            invalid()


def test_close_singular_values_can_flip_leading_direction():
    a = np.diag([1.000001, 1.0])
    b = np.diag([1.0, 1.000001])
    report = compare(a, b, k=1)
    assert report["weights"]["relative_error"] < 2e-6
    assert report["input_subspace"]["principal_angles_degrees"] == [90.0]
    assert report["warnings"]
    for side in ("reference", "candidate"):
        assert report["cutoff"][side]["near_tie"]
        assert report["cutoff"][side]["gap"] == pytest.approx(1e-6)
    assert spectrum(a, k=1)["warnings"]
    assert spectrum(a, k=2)["cutoff"]["status"] == "full_dimension"
    assert not compare(a, b, k=2)["warnings"]
    assert spectrum(np.zeros_like(a))["cutoff"]["status"] == "no_nonzero_subspace"
    clean = compare(np.diag([4.0, 1.0]), np.eye(2), k=1)
    assert not clean["cutoff"]["reference"]["near_tie"]
    assert clean["cutoff"]["candidate"]["near_tie"]
