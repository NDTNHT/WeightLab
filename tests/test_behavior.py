import json

import pytest

from weightlab.behavior import (
    activation_contrast,
    activation_summary,
    behavioral_contrast,
    expert_interaction,
    paired_evaluation,
    rank_candidates,
    routing_summary,
)


def test_paired_and_confidence():
    x = paired_evaluation(
        [True, True, False, False], [True, False, True, False], "test"
    )
    assert x["repaired"] == x["regressed"] == x["both_wrong"] == x["both_correct"] == 1
    assert x["delta"] == 0 and x["mcnemar_p_adjusted"] == 1
    y = paired_evaluation([False] * 10, [True] * 10, "development", 3)
    assert y["mcnemar_p_adjusted"] == 6 / 1024
    assert 0 < y["hoeffding_ci95"][0] < 1
    assert (
        paired_evaluation([True] * 4096, [True, False] * 2048, "test")[
            "hoeffding_ci95"
        ][1]
        < 0
    )
    with pytest.raises(ValueError):
        paired_evaluation([True], [False, False], "test")
    with pytest.raises(ValueError):
        paired_evaluation(["False"], [True], "test")


def test_contrast_and_alignment():
    success = [[3, 4], [0, 4]]
    failure = [[0, 1], [0, 1]]
    report = activation_summary(success, reference=failure)
    assert report["mean_l2"] == 4.5
    assert report["features_by_rms"][0]["feature"] == 1
    features = behavioral_contrast(success, failure)[
        "features_by_absolute_mean_difference"
    ]
    assert features[0]["paired_d"] is None
    assert features[1]["paired_d"] == pytest.approx(2**-0.5)
    json.dumps(features, allow_nan=False)
    with pytest.raises(ValueError):
        behavioral_contrast(success, [[0, 1]])
    with pytest.raises(ValueError):
        activation_summary([[float("nan")]])


def test_routing_and_drift():
    x = routing_summary(
        [[0.1, 0.2, 0.7], [0.2, 0.1, 0.7]],
        2,
        reference=[[0.2, 0.1, 0.7], [0.2, 0.1, 0.7]],
    )
    assert x["changed_set_fraction"] == 0.5
    assert x["mean_selection_margin"] == pytest.approx(0.1)
    assert x["top_experts"][0]["expert"] == 2
    assert sum(pair["tokens"] for pair in x["coactivation"]) == 2
    assert routing_summary([[0.5, 0.5]], 1)["top_experts"][0]["expert"] == 0
    with pytest.raises(ValueError):
        routing_summary([[0.1, 0.2]], 1)
    with pytest.raises(ValueError):
        routing_summary([[1]], 2)


def test_interference_and_search_guardrails():
    result = expert_interaction([False], [True], [True], [False], "calibration")
    assert result["interaction"] == -2 and result["negative_items"] == 1
    base = [False, False, False, True]
    scores = {
        "tradeoff": [True, True, True, False],
        "robust": [True, False, False, True],
    }
    domains = ["math"] * 3 + ["code"]
    ranked = rank_candidates(base, scores, domains, "development")["ranking"]
    assert ranked[0]["name"] == "robust"
    assert not ranked[1]["eligible"] and ranked[1]["worst_domain"] == "code"
    with pytest.raises(ValueError):
        rank_candidates(base, scores, domains, "test")


def test_correlated_tokens_equal_weight_and_aligned_differences():
    observed = [[12], [3], [15], [6]]
    reference = [[2], [3], [5], [2]]
    report = activation_contrast(observed, reference, groups=["a", "b", "a", "a"])
    assert report["pairs"] == 4 and report["independent_units"] == 2
    feature = report["features_by_absolute_mean_difference"][0]
    assert feature["mean_difference"] == pytest.approx(4.0)
    assert feature["paired_d"] == pytest.approx(2**-0.5)
    assert feature["approx_ci95"] is None
    assert report["interval_method"] == "descriptive_only"
    assert (
        behavioral_contrast(observed, reference, groups=["a", "b", "a", "a"]) == report
    )
    assert activation_contrast(observed, reference)[
        "features_by_absolute_mean_difference"
    ][0]["mean_difference"] == pytest.approx(6)


@pytest.mark.parametrize("groups", [["a"], ["a", "a"], ["a", " "], ["a", "x" * 97]])
def test_group_validation(groups):
    with pytest.raises(ValueError):
        activation_contrast([[1], [2]], [[0], [1]], groups=groups)


def test_full_feature_family_and_independent_counts():
    rows = [[1, 0.1], [3, 0.1]] * 20
    zeros = [[0, 0]] * 40
    grouped = activation_contrast(rows, zeros, groups=["a", "b"] * 20)
    assert grouped["features_by_absolute_mean_difference"][0]["approx_ci95"] is None
    baseline = activation_contrast(rows, zeros)
    corrected = activation_contrast(rows, zeros, top=1, trials=3)
    assert corrected["bonferroni_tests"] == 6
    first, second = baseline["features_by_absolute_mean_difference"]
    assert first["approx_ci95"][1] == pytest.approx(2 + 2.241402727604945 / 39**0.5)
    assert second["approx_ci95"] is None and second["paired_d"] is None
    assert (
        corrected["features_by_absolute_mean_difference"][0]["approx_ci95"][1]
        > first["approx_ci95"][1]
    )
    for trials in [True, 0, 1_000_001]:
        with pytest.raises(ValueError):
            activation_contrast(rows, zeros, trials=trials)


def test_tiny_effect_and_large_discordance_are_json_safe():
    small = activation_contrast([[1e-250], [3e-250]], [[0], [0]])
    assert small["features_by_absolute_mean_difference"][0][
        "paired_d"
    ] == pytest.approx(2**0.5)
    large = paired_evaluation([False] * 4096, [True] * 4096, "test")
    assert large["mcnemar_p_underflow"] is True
    assert large["mcnemar_log10_p_adjusted"] == pytest.approx(
        -4095 * 0.3010299956639812
    )
    json.dumps([small, large], allow_nan=False)


def test_router_boundary_ties_and_probability_bounds():
    report = routing_summary([[0.5, 0.5], [0.1, 0.9]], k=1)
    assert report["cutoff_tie_fraction"] == 0.5
    assert report["top_experts"][0]["expert"] == 0
    with pytest.raises(ValueError):
        routing_summary([[1.000001]], k=1)
