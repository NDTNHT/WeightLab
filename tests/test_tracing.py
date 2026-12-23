import json
from math import sqrt

import pytest

from weightlab.tracing import layerwise_semantic_margin, representation_invariance


def test_drift_by_layer():
    x = [[1, 0]] * 3
    y = [[1, 0], [0, 1], [-1, 0]]
    result = representation_invariance(
        [3, 6], ["a", "b", "c"], [x, x], [y, x], [3, 2, 1], [3, 1, -1], "rename"
    )
    first, last = result["layers"]
    assert first["mean_cosine"] == pytest.approx(0)
    assert first["cosine_distance_margin_delta_r"] == pytest.approx(-1)
    assert last["mean_cosine"] == 1
    assert last["l2_margin_delta_r"] is None
    assert result["mean_final_margin_delta"] == -1
    json.dumps(result, allow_nan=False)


def test_zero_vectors_and_tiny_drift():
    report = representation_invariance(
        [2],
        ["a", "b", "c"],
        [[[0]] * 3],
        [[[0], [1e-200], [2e-200]]],
        [0] * 3,
        [0, 1, 2],
        "rotation",
    )
    row = report["layers"][0]
    assert row["mean_cosine"] is None and row["cosine_pairs"] == 0
    assert row["l2_margin_delta_r"] == pytest.approx(1)
    json.dumps(report, allow_nan=False)


def trace(**options):
    args = {
        "blocks": [4, 9],
        "item_ids": ["q"],
        "clean": [[[3, 1]], [[3, 1]]],
        "variant": [[[1, 3]], [[3, 1]]],
        "head": [[1, 0], [0, 1]],
        "correct": ["red"],
        "clean_order": [["red", "blue"]],
        "variant_order": [["blue", "red"]],
        "normalization": "rmsnorm",
    }
    return layerwise_semantic_margin(**(args | options))


def test_rotation_and_lost_lead():
    first, last = trace()["layers"]
    margin = 2 / sqrt(5 + 1e-5)
    assert first["mean_clean_margin"] == pytest.approx(margin)
    assert first["mean_margin_delta"] == 0
    assert first["delta_change_since_previous"] is None
    assert last["mean_variant_margin"] == pytest.approx(-margin)
    assert last["delta_change_since_previous"] == pytest.approx(-2 * margin)
    assert last["lost_lead"] == 1
    assert last["l2_margin_delta_r"] is None
    json.dumps(last, allow_nan=False)


def test_layernorm_affine_and_strongest_competitor():
    row = trace(
        normalization="layernorm",
        norm_weight=[2, 1],
        norm_bias=[1, 0],
        head=[[1, 0], [0, 1], [0, 0]],
        head_bias=[1, 0, 1],
        clean_order=[["red", "blue", "green"]],
        variant_order=[["blue", "red", "green"]],
    )["layers"][0]
    assert row["mean_clean_margin"] == pytest.approx(2 / sqrt(1 + 1e-5) + 1)
    assert row["mean_variant_margin"] == pytest.approx(1 / sqrt(1 + 1e-5) - 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"blocks": [2, 2]},
        {"blocks": [2, 1]},
        {"blocks": [True, 3]},
        {"variant": [[[1, 2]]]},
        {"clean": [[[1]], [[1, 2]]]},
        {"head": [[1, 0], [0]]},
        {"head_bias": [1]},
        {"norm_weight": [1]},
        {"norm_bias": [float("nan"), 0]},
        {"epsilon": 0},
        {"variant_order": [["red", "red"]]},
        {"clean_order": [["red", "green"]]},
        {"correct": ["none"]},
        {"item_ids": [" "]},
        {"item_ids": ["q", "q"]},
    ],
)
def test_invalid_trace(kwargs):
    with pytest.raises(ValueError):
        trace(**kwargs)


def test_no_margin_broadcasting():
    with pytest.raises(ValueError, match="one final"):
        representation_invariance([1], ["a"], [[[1]]], [[[2]]], [1], [1, 2], "rename")


def test_held_out_predictions():
    def score(distances, deltas):
        states = [[[1 + d] for d in distances]]
        return representation_invariance(
            [4], list("abcd"), [[[1]] * 4], states, [0] * 4, deltas, "neutral clause"
        )["layers"][0]["l2_margin_delta_loo_r2"]

    assert score([0, 1, 2, 3], [3, 1, -1, -3]) == pytest.approx(1)
    assert score([0, 1, 2, 3], [1, -1, -1, 1]) < 0
    assert score([0, 0, 0, 1], [1, 2, 3, 4]) is None
    assert score([0, 1, 2, 3], [1] * 4) is None


def test_lead_transitions_within_conditions():
    first, last = trace(clean=[[[1, 1]], [[3, 1]]])["layers"]
    assert first["clean_leads"]["leading"] == 0
    assert first["variant_leads"]["lost_since_previous"] is None
    assert last["clean_leads"] == {
        "leading": 1,
        "gained_since_previous": 1,
        "lost_since_previous": 0,
    }
    assert last["variant_leads"] == {
        "leading": 0,
        "gained_since_previous": 0,
        "lost_since_previous": 1,
    }
