"""Numerical and shape checks for fixed Qwen4 expert calls."""

from contextlib import ExitStack
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


class Qwen4MoeTextExperts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts = 3
        self.act_fn = torch.nn.Identity()
        self.gate_up_proj = torch.ones(3, 2, 1)
        self.down_proj = torch.tensor([1.0, -2.0, 3.0]).view(3, 1, 1)

    def forward(self, *args):
        return "native"


def layer(experts):
    return SimpleNamespace(mlp=SimpleNamespace(experts=experts))


@pytest.mark.parametrize("rows", [1, 7, 32, 64, 128])
@pytest.mark.parametrize("n", [1, 63, 64, 65, 129])
def test_fixed_rows(n, rows, monkeypatch):
    from weightlab.fixed_experts import install_fixed_experts

    experts = Qwen4MoeTextExperts()
    calls = []
    linear = torch.nn.functional.linear

    def observe(x, w):
        calls.append((len(x), w.size(0)))
        return linear(x, w)

    monkeypatch.setattr(torch.nn.functional, "linear", observe)
    x = torch.arange(1, n + 1).float()[:, None]
    routes = torch.tensor([[1, 0]]).repeat(n, 1)
    routes[::2] = torch.tensor([0, 3])
    weights = torch.tensor([[0.25, 0.75]]).repeat(n, 1)
    weights[::2, 0] = 0.5
    expected = x.square() * 0.25
    expected[::2] *= 2
    outputs = []
    experts.register_forward_hook(lambda mod, args, out: outputs.append(out))
    with ExitStack() as ctx:
        install_fixed_experts(ctx, layer(experts), rows)
        actual = experts(x, routes, weights)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert len(outputs) == 1 and outputs[0] is actual
    chunks = sum((count + rows - 1) // rows for count in (n, n // 2))
    assert calls == [(rows, 2), (rows, 1)] * chunks
    assert experts() == "native"


def test_unsupported_and_failure_restore():
    from weightlab.fixed_experts import install_fixed_experts

    with ExitStack() as ctx, pytest.raises(ValueError, match="compatible"):
        install_fixed_experts(ctx, layer(torch.nn.Identity()), 32)
    experts = Qwen4MoeTextExperts()
    with pytest.raises(ValueError, match="expert index"), ExitStack() as ctx:
        install_fixed_experts(ctx, layer(experts), 32)
        experts(torch.ones(1, 1), torch.tensor([[4]]), torch.ones(1, 1))
    assert "forward" not in vars(experts)
    assert experts() == "native"


@pytest.mark.parametrize("rows", [7, 64, 128])
def test_native_qwen4_routing(rows):
    m = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from weightlab.fixed_experts import install_fixed_experts

    cfg = m.Qwen4MoeTextConfig(
        num_experts=4, num_experts_per_tok=2, hidden_size=16, moe_intermediate_size=12
    )
    cfg._experts_implementation = "eager"
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(83)
        experts = m.Qwen4MoeTextExperts(cfg).eval()
        for parameter in experts.parameters():
            parameter.normal_(std=0.1)
        x = torch.randn(157, 16)
        weights, routes = torch.rand(len(x), 4).topk(2)
        routes[::9, 1] = 4
        ref = experts(x, routes, weights)
        with ExitStack() as ctx:
            install_fixed_experts(ctx, layer(experts), rows)
            actual = experts(x, routes, weights)
            single = experts(x[:1], routes[:1], weights[:1])
        torch.testing.assert_close(actual, ref, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(single, actual[:1], atol=0, rtol=0)
