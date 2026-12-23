import json

import numpy as np
import pytest

from weightlab.controls import random_control_distribution as generate
from weightlab.experiments import digest

ARGS = {
    "location": "block.3.q_proj[:2,:3]",
    "base": [[1, 0, 0], [0, 1, 0]],
    "target_update": [[0.25, 0, 0], [0, 0, 0]],
    "count": 4,
    "seed": 5,
}


def run(**kwargs):
    return generate(**(ARGS | kwargs))


@pytest.mark.parametrize("precision", ["fp64", "fp32", "fp16", "bf16"])
def test_replay(precision):
    report = run(precision=precision)
    assert json.loads(json.dumps(report, allow_nan=False)) == run(precision=precision)
    assert report["controls"] != run(seed=12, precision=precision)["controls"]
    assert len({c["id"] for c in report["controls"] + [report["target"]]}) == 5
    for c in report["controls"]:
        matrix = np.array(c["replacement"])
        delta = matrix - ARGS["base"]
        assert digest(matrix, wide=True) == c["id"]
        assert np.linalg.matrix_rank(delta) == c["rank"] == 1
        assert np.linalg.norm(delta) == pytest.approx(0.25, rel=0.02)
        if precision == "fp16":
            np.testing.assert_array_equal(matrix, matrix.astype("float16"))


def test_activation_selection_and_rank_two():
    args = {
        "target_update": [[1, 0, 0], [0, 2, 0]],
        "inputs": [[2, 0, 1], [0, 1, 0]],
        "precision": "fp64",
    }
    result = run(**args, candidates=16)
    first = run(**args, candidates=1)["controls"][0]
    assert (
        result["controls"][0]["activation_abs_error"] <= first["activation_abs_error"]
    )
    for c in result["controls"]:
        delta = np.array(c["replacement"]) - ARGS["base"]
        assert c["rank"] == np.linalg.matrix_rank(delta) == 2
        actual = np.linalg.norm(args["inputs"] @ delta.T, axis=1).mean()
        assert c["mean_activation_l2"] == pytest.approx(actual)
        assert c["activation_abs_error"] == pytest.approx(abs(actual - 2))


def test_guide_example():
    report = run(
        location="demo:block.3.q_proj[:2,:3]",
        precision="fp16",
        candidates=16,
        inputs=[[1, 0, 0], [1, 1, 1]],
    )
    assert report["target"]["mean_activation_l2"] == 0.25
    assert len(report["controls"]) == 4
    json.dumps(report, allow_nan=False)


def test_disturbance_bound_is_enforced_and_bound_to_experiment():
    args = {
        "inputs": [[1, 2, 3]],
        "target_update": [[1, 0, 0], [0, 2, 0]],
        "precision": "fp64",
        "candidates": 4,
    }
    original = run(**args)
    worst = max(c["activation_abs_error"] for c in original["controls"])
    assert worst > 0
    matched = run(**args, activation_abs_tolerance=worst)
    assert matched["controls"] == original["controls"]
    assert matched["experiment_id"] != original["experiment_id"]
    with pytest.raises(ValueError, match="exceeds activation_abs_tolerance"):
        run(**args, activation_abs_tolerance=worst / 2)
    with pytest.raises(ValueError, match="requires calibration inputs"):
        run(activation_abs_tolerance=0)
    assert run(inputs=[[0, 0, 0]], activation_abs_tolerance=0)["controls"]


def test_integer_shared_grid():
    result = run(precision="int8", scale=0.01, candidates=32)
    assert result["encoding"]["scale"] == 0.01
    for c in result["controls"]:
        codes = np.array(c["replacement"]) / 0.01
        np.testing.assert_allclose(codes, codes.round())


def test_comparison_requires_matching_ids():
    report = run()
    outcomes = {c["id"]: value for c, value in zip(report["controls"], [2, 1, 0, -1])}
    assert report["comparison"] is None
    replay = {
        "control_outcomes": outcomes,
        "target_outcome": 1,
        "experiment_id": report["experiment_id"],
    }
    scores = run(**replay)["comparison"]
    assert scores["control_mean"] == 0.5
    assert scores["ties"] == 1 and scores["empirical_upper_tail"] == 0.5
    assert scores["plus_one_upper_tail"] == 0.6
    assert scores["at_most_target"] == 3
    assert scores["empirical_lower_tail"] == 0.75
    assert scores["plus_one_lower_tail"] == 0.8
    with pytest.raises(ValueError, match="ID"):
        run(**replay, seed=8)
    with pytest.raises(ValueError, match="control ID"):
        run(**(replay | {"control_outcomes": dict(list(outcomes.items())[1:])}))
    with pytest.raises(ValueError, match="experiment_id"):
        run(control_outcomes=outcomes, target_outcome=1)


@pytest.mark.parametrize(
    "change",
    [
        {"location": "block.4.q_proj[:2,:3]"},
        {"evaluation_context": "held-out-v2:margin"},
        {"target_update": [[-0.25, 0, 0], [0, 0, 0]]},
        {"norm_tolerance": 0.03},
        {"candidates": 9},
        {"inputs": [[1, 0, 0]]},
    ],
)
def test_rejects_outcomes_from_another_experiment(change):
    request = {"evaluation_context": "held-out-v1:margin"}
    report = run(**request)
    changed = request | change
    other = run(**changed)
    if "location" in change or "evaluation_context" in change:
        assert report["controls"] == other["controls"]
    assert report["experiment_id"] != other["experiment_id"]
    with pytest.raises(ValueError, match="experiment ID"):
        run(
            **changed,
            experiment_id=report["experiment_id"],
            target_outcome=0,
            control_outcomes={c["id"]: 0 for c in report["controls"]},
        )


@pytest.mark.parametrize(
    "change",
    [
        {"base": [[1], [1, 2]]},
        {"base": [[0]]},
        {"base": [[float("nan")]]},
        {"count": 129},
        {"seed": True},
        {"candidates": 0},
        {"inputs": [[1]]},
        {"target_outcome": 1},
        {"precision": "fp16", "target_update": [[1e-10, 0, 0], [0, 0, 0]]},
        {"target_update": [[0] * 3] * 2},
        {"base": [[1] * 64] * 64, "target_update": [[1] * 64] * 64, "count": 128},
    ],
)
def test_invalid(change):
    with pytest.raises(ValueError):
        run(**change)
