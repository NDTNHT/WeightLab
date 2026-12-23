import json

import pytest

from weightlab.decisions import answer_position_bias, decision_boundary_sensitivity


def variant(answers="xy", labels="AD", scores=(0, 1), system="letters"):
    return {
        "answers": list(answers),
        "labels": list(labels),
        "scores": list(scores),
        "system": system,
    }


def analyze(*variants):
    return answer_position_bias(
        [{"item": "q", "correct": "x", "variants": list(variants)}]
    )


def test_label_vs_last_requires_disagreement():
    r = analyze(
        variant(),
        variant(labels="DA", scores=(2, 1)),
        variant(labels="DA"),
        variant(labels="DA", scores=(0, 0)),
    )
    assert r["overall"]["label_vs_last"]["D"] == {
        "n": 2,
        "chose_label": 1,
        "chose_last": 1,
        "chose_other": 0,
    }
    assert "D" not in analyze(variant(), variant("yx"))["overall"]["label_vs_last"]


def test_choose_d_not_last():
    report = analyze(
        variant(),
        variant(labels="DA", scores=(0.05, 0)),
        variant("yx"),
        variant(labels="12", system="numbers"),
    )
    relabel = report["contrasts"]["relabel_only"]
    assert relabel["label_stability"] == 1 and relabel["semantic_stability"] == 0
    assert relabel["chose_last_both"] == 0 and relabel["last_label_changed_pairs"] == 1
    assert report["overall"]["labels"]["D"]["rate"] == 1
    assert report["by_uncertainty"]["uncertain"]["last_rate"] == 0
    assert report["by_system"]["numbers"]["last_rate"] == 1
    assert report["contrasts"]["reorder_only"]["absolute_margin_shift"]["mean"] == 2
    last = analyze(variant(), variant(labels="DA"))["contrasts"]["relabel_only"]
    assert last["chose_last_both"] == 1 and last["label_stability"] == 0
    assert last["semantic_stability"] == 1


def test_system_contrasts_require_fixed_answer_order_and_separate_relabeling():
    contrasts = analyze(
        variant(),
        variant(system="other", scores=(2, 0)),
        variant(system="digits", labels="12"),
        variant("yx", system="third"),
    )["contrasts"]
    assert contrasts["system_change"]["pairs"] == 1
    assert contrasts["system_change"]["absolute_margin_shift"]["mean"] == 3
    mixed = contrasts["system_and_label_change"]
    assert mixed["pairs"] == 2
    assert mixed["same_alphabet_pairs"] == 0
    assert mixed["absolute_margin_shift"]["mean"] == 1.5
    assert sum(group["pairs"] for group in contrasts.values()) == 3


def test_no_first_position_tie_bias():
    r = analyze(variant(scores=(1, 1)), variant("yx", scores=(2, 2)))
    assert r["overall"]["ties"] == 2 and r["overall"]["last_rate"] is None
    assert r["contrasts"]["reorder_only"]["semantic_stability"] is None
    json.dumps(r, allow_nan=False)


def test_signed_shift_is_oriented_by_correct_position():
    first = variant(scores=(2, 0))
    last = variant("yx", scores=(1, 0))
    for variants in [(first, last), (last, first)]:
        contrast = analyze(*variants)["contrasts"]["reorder_only"]
        assert contrast["correct_last_pairs"] == 1
        assert contrast["margin_last_minus_nonlast"]["mean"] == -3
    relabel = analyze(first, variant(labels="DA"))["contrasts"]["relabel_only"]
    assert relabel["correct_last_pairs"] == 0
    assert relabel["margin_last_minus_nonlast"] is None


@pytest.mark.parametrize(
    "bad",
    [
        variant("xz"),
        variant(labels="DD"),
        variant(scores=(0,)),
        variant(scores=(0, float("nan"))),
        variant("xx"),
    ],
)
def test_alignment(bad):
    with pytest.raises(ValueError):
        analyze(variant(), bad)


def test_hidden_regression_and_boundary():
    pairs = [
        {"item": str(i), "baseline": a, "edited": b}
        for i, (a, b) in enumerate(
            [(2, 0.01), (0.1, -0.2), (-2, -1), (-0.1, 2), (0, 0)]
        )
    ]
    r = decision_boundary_sensitivity(pairs, trials=3)
    assert r["overall"]["change"]["mean"] == pytest.approx(0.162)
    assert r["overall"]["change"]["min"] == -1.99
    assert r["accuracy"]["delta"] == 0 and r["accuracy"]["regressed"] == 1
    assert r["by_baseline"]["high_correct"]["worsened"] == 1
    assert r["by_baseline"]["low_incorrect"]["n"] == 2
    assert r["by_baseline"]["high_incorrect"]["improved"] == 1
    assert r["by_baseline"]["low_correct"]["regressed"] == 1
    assert r["by_baseline"]["high_correct"]["edited_counts"]["low_correct"] == 1
    assert r["by_baseline"]["low_incorrect"]["edited_counts"] == {
        "high_correct": 1,
        "high_incorrect": 0,
        "low_correct": 0,
        "low_incorrect": 1,
    }
    assert r["worst_declines"][0]["item"] == "0"
    with pytest.raises(ValueError):
        decision_boundary_sensitivity(pairs * 2)
    with pytest.raises(ValueError):
        decision_boundary_sensitivity(pairs, threshold=-1)
