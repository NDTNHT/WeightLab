import json

import pytest

from weightlab.causal import counterfactual_patch, expert_causal_contribution
from weightlab.runtime import intervention_run

P = {"item": "q", "baseline": -1, "donor": 1, "patched": 0.5, "control": 0}
E = {
    "item": "q",
    "baseline": 1,
    "weakened": -1,
    "strengthened": 2,
    "control": 0.2,
    "selected": True,
}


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
