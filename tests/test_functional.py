import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from weightlab.checkpoint import Checkpoint
from weightlab.expert_scan import EMBED, PREFIX
from weightlab.functional import mixtures, replay, route


@pytest.fixture
def fixture(tmp_path):
    root = tmp_path / "base"
    root.mkdir()
    cfg = {
        "num_hidden_layers": 1,
        "num_experts": 4,
        "hidden_size": 3,
        "moe_intermediate_size": 2,
        "num_experts_per_tok": 2,
    }
    (root / "config.json").write_text(json.dumps(cfg))
    rng = np.random.default_rng(32)
    base = PREFIX.format(0)
    arrays = {
        EMBED: rng.normal(size=(9, 3)).astype("f"),
        base + "gate.weight": rng.normal(size=(4, 3)).astype("f"),
        base + "experts.gate_up_proj": rng.normal(size=(4, 4, 3)).astype("f"),
        base + "experts.down_proj": rng.normal(size=(4, 3, 2)).astype("f"),
    }
    save_file(arrays, str(root / "weights.safetensors"))
    return {
        "root": root,
        "output": tmp_path / "out",
        "layers": [0],
        "expert": 1,
        "start": 0,
        "count": 9,
        "controls": 2,
    }, arrays


def test_dense(fixture):
    args, a = fixture
    cp = Checkpoint(args["root"])
    x = a[EMBED].astype(float)
    b = PREFIX.format(0)
    s = x @ a[b + "gate.weight"].T
    ids, w = route(s, 2)
    expected = np.zeros_like(x)
    for i, v in enumerate(x):
        probs = np.exp(s[i, ids[i]])
        for j, c in zip(ids[i], probs / probs.sum(), strict=True):
            g, u = np.split(a[b + "experts.gate_up_proj"][j] @ v, 2)
            expected[i] += c * (
                a[b + "experts.down_proj"][j] @ (u * g / (1 + np.exp(-g)))
            )
    y = mixtures(cp, b, x, np.stack([w, w]))
    np.testing.assert_allclose(y[0], expected, atol=1e-12)
    np.testing.assert_array_equal(y[0], y[1])


def test_capture_matches(fixture, tmp_path):
    args, a = fixture
    r = replay(**args)
    assert json.loads((args["output"] / "report.json").read_text()) == r
    cap = tmp_path / "cap"
    cap.mkdir()
    save_file({"router_input.0": a[EMBED]}, str(cap / "rows.safetensors"))
    s = replay(**(args | {"output": tmp_path / "other", "captures": cap}))
    assert r["layers"] == s["layers"] and r["input_kind"] != s["input_kind"]
    result = r["layers"][0]
    assert len({i["expert"] for i in [result["target"], *result["controls"]]}) == 3
    for c in result["controls"]:
        assert c["delta_l2"] == pytest.approx(result["target"]["delta_l2"])
    with pytest.raises(ValueError):
        replay(**args)


def test_null(fixture):
    r = replay(**fixture[0], factor=1)["layers"][0]
    assert r["target"]["output_delta_l2"] == r["control_median_delta_l2"] == 0


def test_pre_hook(fixture, tmp_path):
    torch = pytest.importorskip("torch")
    from weightlab.functional import capture_router_inputs

    args, a = fixture
    router = torch.nn.Linear(3, 4, bias=False, dtype=torch.float64).eval()
    router.weight.data.copy_(torch.from_numpy(a[PREFIX.format(0) + "gate.weight"]))
    x = torch.from_numpy(a[EMBED]).double().reshape(3, 3, 3).transpose(0, 1)
    rows = [8, 0, 4, 2]
    data = capture_router_inputs({0: router}, lambda: router(x), rows=rows)
    assert not router._forward_pre_hooks
    expected = x.reshape(-1, 3)[rows]
    np.testing.assert_array_equal(data["router_input.0"], expected.numpy())
    cap = tmp_path / "inputs"
    cap.mkdir()
    save_file(data, str(cap / "inputs.safetensors"))
    result = replay(**(args | {"start": None, "captures": cap, "count": len(rows)}))
    ref = router(expected).topk(2).indices.tolist()
    assert result["layers"][0]["baseline_top_k"] == ref
    flat = capture_router_inputs(
        {0: router}, lambda: router(x.reshape(-1, 3)), rows=rows
    )
    np.testing.assert_array_equal(flat["router_input.0"], data["router_input.0"])
    for call in (lambda: None, lambda: (router(x), router(x)), lambda: router(x[0])):
        with pytest.raises(ValueError):
            capture_router_inputs({0: router}, call, rows=rows)
        assert not router._forward_pre_hooks


def test_edited_mixture(fixture):
    args, a = fixture
    b = PREFIX.format(0)
    x = a[EMBED].astype(float)
    result = replay(**args)["layers"][0]
    # Independent dense reference: all experts, then explicit edited router matmul.
    values = []
    for gu, down in zip(
        a[b + "experts.gate_up_proj"], a[b + "experts.down_proj"], strict=True
    ):
        g, u = np.split(x @ gu.T, 2, axis=1)
        values.append(((g / (1 + np.exp(-g))) * u) @ down.T)

    def run(row, scale):
        router = a[b + "gate.weight"].astype(float)
        router[row] *= scale
        s = x @ router.T
        keep = np.argsort(-s, axis=1)[:, :2]
        m = np.zeros_like(s)
        for i, which in enumerate(keep):
            m[i, which] = np.exp(s[i, which])
        return np.einsum(
            "ij,jid->id", m / m.sum(axis=1, keepdims=True), np.array(values)
        )

    base = run(1, 1)
    for plan in [result["target"], *result["controls"]]:
        ref = run(plan["expert"], plan["factor"])
        np.testing.assert_allclose(
            plan["per_input_delta_l2"], np.linalg.norm(ref - base, axis=1), atol=1e-12
        )
        assert plan["relative_shift"] == pytest.approx(
            np.linalg.norm(ref - base) / np.linalg.norm(base)
        )


def test_ties():
    ids, w = route(np.array([[1000.0, 1000.0, 1000.0]]), 2)
    assert ids.tolist() == [[0, 1]] and w.tolist() == [[0.5, 0.5, 0.0]]


@pytest.mark.parametrize(
    "change",
    [
        {"count": 10},
        {"factor": float("nan")},
        {"layers": [0, 0]},
        {"expert": 4},
        {"controls": 4},
        {"start": -1},
    ],
)
def test_reject(fixture, change):
    args = fixture[0]
    with pytest.raises(ValueError):
        replay(**(args | change))
    assert not args["output"].exists()


@pytest.mark.parametrize("bad", ["nan", "wrong", "width", "nested"])
def test_bad_capture(fixture, tmp_path, bad):
    args, a = fixture
    cap = tmp_path / "cap"
    cap.mkdir()
    if bad == "nan":
        a[EMBED][0, 0] = np.nan
    if bad == "nested":
        args["output"] = cap / "result"
    save_file(
        {
            "router_input.1" if bad == "wrong" else "router_input.0": a[EMBED][
                :, :2
            ].copy()
            if bad == "width"
            else a[EMBED]
        },
        str(cap / "cap.safetensors"),
    )
    with pytest.raises(ValueError):
        replay(**args, captures=cap)
    assert not args["output"].exists()
