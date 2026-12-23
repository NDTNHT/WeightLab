import json

import pytest

from weightlab.causal import counterfactual_patch, expert_causal_contribution
from weightlab.runtime import expert_trial, intervention_run, patch_trial

P = {"item": "q", "baseline": -1, "donor": 1, "patched": 0.5, "control": 0}
E = {
    "item": "q",
    "baseline": 1,
    "weakened": -1,
    "strengthened": 2,
    "control": 0.2,
    "selected": True,
}


def test_paired_restoration_uses_only_eligible_items():
    rows = [
        dict(P, identity=0.001),
        dict(P, item="b", patched=0, control=1, identity=-1),
        dict(P, item="c", control=1, identity=-1),
        dict(P, item="d", patched=-1, identity=-1),
        dict(P, item="e", patched=-100, baseline=1, identity=1),
        dict(P, item="f", patched=100, donor=0, identity=-1),
    ]
    r = counterfactual_patch("residual", rows, "test")
    assert r["eligible"] == 4
    assert r["restored_only_by_patch"] == r["restored_only_by_control"] == 1
    assert r["restored_by_both"] == r["restored_by_neither"] == 1
    assert r["control_restoration_rate"] == 0.5
    assert r["net_restoration_rate"] == 0
    assert r["eligible_patch_vs_control"]["mean_delta"] == -0.5
    assert r["identity_decision_flips"] == r["restored_with_identity_flip"] == 1
    empty = counterfactual_patch("residual", [dict(P, donor=0)], "test")
    assert empty["eligible_patch_vs_control"] is empty["net_restoration_rate"] is None
    assert empty["identity_decision_flips"] is None


def test_restoration_and_controls():
    rows = [
        dict(P, identity=-1, reverse=-1),
        dict(P, item="r", baseline=0.2, patched=0, identity=0.1, reverse=0.5),
    ]
    r = counterfactual_patch("layer", rows, "test")
    assert r["eligible"] == r["restored_only_by_patch"] == 1
    assert r["gap_fraction_recovered"] == 0.75
    assert (
        r["patch_vs_baseline"]["regressed"] == r["reverse_vs_donor"]["regressed"] == 1
    )
    assert r["identity_max_abs_drift"] == 0.1
    for donor in [0, 1e-300]:
        r = counterfactual_patch("layer", [dict(P, donor=donor, baseline=0)], "test")
        assert r["gap_fraction_recovered"] is None
        json.dumps(r, allow_nan=False)


@pytest.mark.parametrize(
    "rows",
    [
        [P, P],
        [dict(P, donor=True)],
        [dict(P, control=float("nan"))],
        [P, dict(P, item="r", identity=0)],
        [],
        [dict(P, extra=1)],
    ],
)
def test_bad_patch(rows):
    with pytest.raises(ValueError):
        counterfactual_patch("t", rows, "test")


def test_routed_conditions():
    rows = [
        E,
        dict(E, item="r", selected=False),
        dict(E, condition="other", selected=False),
    ]
    a, b = expert_causal_contribution("e", rows, "development")["conditions"]
    assert a["selection_rate"] == 0.5 and a["unselected_drift_count"] == 1
    assert a["routed_effects"]["mean_baseline_minus_weakened"] == 2
    assert a["routed_effects"]["mean_baseline_minus_replacement"] == 0.8
    assert b["routed_effects"] is None
    with pytest.raises(ValueError):
        expert_causal_contribution("e", [E], "test", weak_factor=1)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_torch_patch_and_cleanup(dtype):
    torch = pytest.importorskip("torch")

    class Pair(torch.nn.Module):
        def forward(self, x):
            return x, None

    m = Pair().eval()
    x = torch.ones(1, 2, 3, dtype=getattr(torch, dtype))

    def run(**kw):
        return intervention_run(m, lambda: m(m(x)[0]), output_index=0, **kw)

    (out, aux), before = run(
        donor=torch.full((1, 3), 3.0), features=[0, 2], token=0, call=1
    )
    assert aux is None and out.tolist() == [[[3, 1, 3], [1, 1, 1]]]
    assert before.dtype == out.dtype == x.dtype
    assert before.tolist() == [[1, 1, 1]] and x.sum() == 6
    for kw in [{"donor": x}, {"features": [0, 0]}, {"token": 2}, {"call": 2}]:
        with pytest.raises(ValueError):
            run(**kw)
    with pytest.raises(ZeroDivisionError):
        intervention_run(m, lambda: 1 / 0)
    assert not m._forward_hooks


def test_expert_dispatch_end_to_end():
    torch = pytest.importorskip("torch")
    m = torch.nn.Identity().eval()
    x = torch.tensor([[5.0, 3.0], [1.0, 2.0]])

    def forward():
        y = m(x)
        assert torch.equal(y[0], x[0])
        return (y[1, 0] - 1.5).item()

    def score(**kw):
        return intervention_run(m, forward, **kw)[0]

    row = dict(
        E,
        baseline=score(),
        weakened=score(factor=0),
        strengthened=score(factor=2),
        control=score(donor=torch.tensor([[0.75, 2.0]])),
    )
    result = expert_causal_contribution("e", [row], "test", strong_factor=2)
    assert (
        result["conditions"][0]["routed_effects"]["strengthened_vs_baseline"][
            "repaired"
        ]
        == 1
    )
    assert forward() == -0.5 and not m._forward_hooks


def test_matched_expert_conditions_control_for_routing():
    clean = [dict(E, condition="clean", item=x) for x in "abc"]
    other = [
        dict(E, condition="noise", baseline=-1, weakened=1, control=-2),
        dict(E, condition="noise", item="b", selected=False),
    ]
    rows = [
        *other,
        *clean,
        dict(E, condition="clean"),
        dict(E, condition="solo", item="s"),
    ]
    (pair,) = expert_causal_contribution("e", rows, "test")["matched_conditions"]
    assert (pair["first"], pair["second"]) == ("clean", "noise")
    assert pair["matched_items"] == 2
    assert pair["routed_both"] == pair["routed_first_only"] == 1
    weak = pair["effects"]["baseline_minus_weakened"]
    assert weak["helpful_to_harmful"] == 1 and weak["mean_change"] == -4
    assert pair["effects"]["baseline_minus_control"]["mean_change"] == pytest.approx(
        0.2
    )


@pytest.mark.parametrize("axis", [1, 2])
def test_patch_trial_aligned_heads_and_subspace(axis):
    torch = pytest.importorskip("torch")
    module = torch.nn.Identity().eval()
    q = torch.tensor([[1.0, 1.0]]) / 2**0.5

    def forward(pos, values):
        x = torch.zeros(1, 3, 2, 2, dtype=torch.float16)
        x[0, pos, 1] = torch.tensor(values)

        def run():
            y = module(x.movedim(2, axis)).movedim(axis, 2)
            assert torch.equal(y[:, :, 0], x[:, :, 0])
            assert torch.count_nonzero(y) <= 2
            row = y[0, pos, 1]
            # The orthogonal component belongs to the recipient.
            assert (row[0] - row[1]).item() == values[0] - values[1]
            return row.sum().item()

        return run

    clean = forward(0, [4, 0])
    noisy = forward(1, [-1, -1])
    unrelated = forward(2, [-3, 1])
    row = patch_trial(
        module,
        "q",
        clean,
        noisy,
        unrelated,
        head=1,
        head_axis=axis,
        donor_token=0,
        token=1,
        control_token=2,
        basis=q,
    )
    assert row == dict(
        P, donor=4, baseline=-2, patched=4, reverse=-2, identity=-2, control=-2
    )
    assert counterfactual_patch("head", [row], "test")["restored_only_by_patch"] == 1
    assert noisy() == -2 and clean() == 4 and not module._forward_hooks
    for args in [{"basis": q * 2}, {"basis": q, "features": [0]}, {"head": 2}]:
        with pytest.raises(ValueError):
            intervention_run(module, noisy, **({"head": 1, "head_axis": axis} | args))
        assert not module._forward_hooks


def test_expert_trial_dispatch_and_unselected_drift():
    torch = pytest.importorskip("torch")
    module = torch.nn.Identity().eval()
    x = torch.tensor([[1.0, 2.0], [10.0, 9.0]])

    def forward():
        y = module(x)
        assert torch.equal(y[1], x[1])
        return y[0].sum().item() - 4

    selected = expert_trial(
        module,
        "a",
        forward,
        token=0,
        selected=True,
        replacement=torch.tensor([[3.0, 2.0]]),
    )
    assert selected == dict(
        E,
        item="a",
        condition="all",
        baseline=-1,
        weakened=-4,
        strengthened=0.5,
        control=1,
    )
    scores = iter([1, 1, 1, 2])
    skipped = expert_trial(module, "b", lambda: next(scores), selected=False)
    report = expert_causal_contribution("e", [selected, skipped], "test")
    assert report["conditions"][0]["unselected_drift_count"] == 1
    with pytest.raises(ValueError):
        expert_trial(module, "a", forward, selected=True)
    assert not module._forward_hooks and forward() == -1
