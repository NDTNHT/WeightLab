from types import SimpleNamespace

import pytest

from weightlab.block_replay import ReplayPlan, replay, temporary_edit
from weightlab.checkpoint import decoder_depth
from weightlab.job_worker import parse_options
from weightlab.jobs import Jobs


@pytest.mark.parametrize(
    ("depth", "block"), [(n, k) for n in (1, 3, 12, 40, 48) for k in range(n)]
)
def test_independent_full_forward(depth, block):
    torch = pytest.importorskip("torch")
    model = [torch.nn.Linear(2, 2, bias=False) for _ in range(depth)]
    with torch.no_grad():
        for i, layer in enumerate(model):
            layer.weight.copy_(torch.tensor([[1.0, 0.01], [0.001 * (i + 1), 1.0]]))
        x = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
        saved = [layer.weight.clone() for layer in model]
        calls = []
        loaded = []

        def load(i):
            loaded.append(i)
            return model[i]

        def run(layer, h):
            calls.append(model.index(layer))
            return layer(h)

        plan = ReplayPlan(
            block=block, count=2, tensor="weight", bounds=[[0, 1], [0, 1]], value=0.5
        )
        baseline, edited, trace, change = replay(
            plan, x, load, run, torch.tensor([2, 1]), depth=depth
        )
        clean = x
        expected = x
        for i, w in enumerate(saved):
            clean = torch.nn.functional.linear(clean, w)
            other = w.clone()
            if i == block:
                other[0, 0] = 0.5
            expected = torch.nn.functional.linear(expected, other)
            assert torch.equal(model[i].weight, w)
        assert torch.equal(clean, baseline) and torch.equal(expected, edited)
        assert not torch.equal(clean, edited)
        assert [t["block"] for t in trace] == list(range(block, depth))
        assert change["changed"] == 1 and change["selected"] == 1
        assert calls == list(range(block)) + [
            i for i in range(block, depth) for _ in range(2)
        ]
        assert loaded == list(range(depth))


def test_restore_on_failure_and_sham():
    torch = pytest.importorskip("torch")
    layer = torch.nn.Linear(2, 2)
    original = layer.weight.clone()
    with (
        pytest.raises(RuntimeError, match="injected"),
        temporary_edit(
            layer, ReplayPlan(block=0, tensor="weight", operation="set", value=0)
        ),
    ):
        assert not layer.weight.any()
        raise RuntimeError("injected")
    assert torch.equal(layer.weight, original)
    with temporary_edit(layer, ReplayPlan(block=0, tensor="weight", value=1)) as change:
        assert change["changed"] == 0
    with temporary_edit(
        layer, ReplayPlan(block=39, tensor="weight", operation="add", value=1)
    ):
        assert torch.equal(layer.weight, original + 1)
    assert torch.equal(layer.weight, original)


@pytest.mark.parametrize("scope", ["all", "last"])
@pytest.mark.parametrize("value", [0, 1, 0.5])
def test_residual_positions(scope, value):
    torch = pytest.importorskip("torch")
    plan = ReplayPlan(block=28, operation="residual", scope=scope, value=value, count=2)
    x = torch.zeros(2, 3, 2)
    ends = torch.tensor([0, 2])
    clean, changed, trace, edit = replay(
        plan, x, lambda i: i, lambda i, h: h + 1, ends, depth=40
    )
    expected = clean.clone()
    w = (
        (torch.arange(2), ends)
        if scope == "last"
        else torch.arange(3)[None, :] <= ends[:, None]
    )
    expected[w] -= 1 - value
    assert torch.equal(expected, changed) and edit is None and len(trace) == 12


@pytest.mark.parametrize(
    "params",
    [
        {"block": -1},
        {"block": True},
        {"block": "3"},
        {"value": float("nan")},
        {"value": float("inf")},
        {"value": True},
        {"operation": "eval"},
        {"bounds": [[0, 0]]},
        {"bounds": [[0, 1, 2]]},
        {"tensor": "../weight"},
        {"count": 0},
        {"count": 257},
        {"scope": "last"},
        {"operation": "residual"},
        {"path": "foo"},
    ],
)
def test_invalid_options(params):
    with pytest.raises(ValueError):
        parse_options(
            {
                "kind": "block_replay",
                "block": 13,
                "value": 0.8,
                "tensor": "mlp.gate.weight",
                **params,
            },
        )


def test_preflight(tmp_path):
    prefix = "model.layers."
    cp = SimpleNamespace(
        identity="arbitrary",
        config={"model_type": "llama", "num_hidden_layers": 14},
        root=tmp_path / "model",
        tensors={
            f"{prefix}{i}.mlp.gate.weight": SimpleNamespace(
                shape=(256, 2048), dtype="BF16"
            )
            for i in range(14)
        },
    )
    from weightlab.block_replay import replay_catalog

    info = replay_catalog(cp, "replay")
    assert info["block_range"] == [0, 13]
    assert info["options"]["properties"]["block"]["maximum"] == 13
    opt = {
        "block": 13,
        "tensor": "mlp.gate.weight",
        "bounds": [[27, 28], [0, 2048]],
        "value": 0.9,
    }
    ReplayPlan.model_validate(opt).preflight(cp)
    for invalid in (
        {"bounds": [[0, 5]]},
        {"bounds": [[0, 257], [0, 1]]},
        {"block": 14},
        {"tensor": "lm_head.weight"},
    ):
        with pytest.raises(ValueError):
            ReplayPlan.model_validate({**opt, **invalid}).preflight(cp)
    with pytest.raises(ValueError, match="4,000,000"):
        ReplayPlan(block=1, tensor="mlp.experts.down_proj", value=0.1).selection(
            (256, 2048, 512)
        )


@pytest.mark.parametrize("n", [1, 4, 32, 40, 64, 80])
def test_dynamic_depth(n):
    config = {
        "text_config": {"num_hidden_layers": n, "mtp_num_hidden_layers": 1},
        "vision_config": {"num_hidden_layers": 70},
    }
    names = [
        f"model.language_model.layers.{i}.self_attn.k_proj.weight" for i in range(n)
    ]
    names += ["model.visual.layers.900.weight", "mtp.layers.0.weight"]
    assert decoder_depth(config, names) == decoder_depth({}, names) == n
    assert (
        decoder_depth(
            {"n_layer": n}, [f"transformer.h.{i}.attn.weight" for i in range(n)]
        )
        == n
    )
    config["model_type"] = "llama"
    cp = SimpleNamespace(
        identity="arbitrary",
        config=config,
        tensors=dict.fromkeys(names, SimpleNamespace(shape=(8, 8), dtype="F32")),
    )
    assert ReplayPlan(block=n - 1, operation="residual", value=1).preflight(cp) == n
    with pytest.raises(ValueError, match="decoder block"):
        ReplayPlan(block=n, operation="residual", value=0).preflight(cp)


@pytest.mark.parametrize(
    ("config", "names"),
    [
        ({}, []),
        ({"num_hidden_layers": True}, []),
        ({"num_hidden_layers": 0}, []),
        ({"num_hidden_layers": 4, "n_layer": 3}, []),
        ({"num_hidden_layers": 3}, ["model.layers.0.weight"]),
        ({}, ["model.layers.0.weight", "model.layers.2.weight"]),
        ({}, ["model.layers.0.weight", "transformer.h.0.weight"]),
    ],
)
def test_depth_fails_closed(config, names):
    with pytest.raises(ValueError):
        decoder_depth(config, names)


def test_no_decoder_on_malformed_text(tmp_path):
    cp = SimpleNamespace(
        identity="arbitrary",
        root=tmp_path / "model",
        config={"text_config": []},
        tensors={},
    )
    catalog = Jobs(tmp_path / "jobs").catalog(cp)["experiments"]["block_replay"]
    assert not catalog["enabled"] and catalog["missing_requirements"]


def test_multimodal_decoder_priority():
    names = [
        "model.language_model.layers.0.weight",
        "model.layers.0.weight",
        "model.layers.1.weight",
    ]
    assert decoder_depth({"text_config": {"num_hidden_layers": 1}}, names) == 1


def test_replay_depth_is_not_a_client_option():
    with pytest.raises(ValueError):
        parse_options(
            {
                "kind": "block_replay",
                "block": 0,
                "value": 0.1,
                "operation": "residual",
                "depth": 41,
            },
        )


def test_streamed_signature():
    from weightlab.adapters import adapter

    matrix = SimpleNamespace(shape=(3, 6), dtype="F32")
    prefix = "model.language_model."
    cp = SimpleNamespace(
        config={
            "model_type": "qwen4_moe",
            "text_config": {
                "num_hidden_layers": 1,
                "ple_layer_ids": [1],
                "vocab_size": 3,
                "hidden_size": 6,
            },
        },
        tensors={
            prefix + "embed_tokens.weight": matrix,
            "lm_head.weight": matrix,
            prefix + "layers.0.mlp.gate.weight": matrix,
        },
    )
    with pytest.raises(ValueError, match="PLE"):
        adapter(cp)
    cp.tensors[prefix + "layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight"] = (
        matrix
    )
    assert adapter(cp) == ("qwen4_stream", "model.language_model.layers", 1)
    cp.config["text_config"]["hidden_size"] = 9
    with pytest.raises(ValueError, match="shapes"):
        adapter(cp)
