from contextlib import ExitStack

import pytest

hooks = pytest.importorskip("weightlab.intervention_hooks", exc_type=ImportError)


def test_recurrent_write_and_read():
    torch = pytest.importorskip("torch")
    x = torch.ones(1, 3, 1, 1)
    rate = torch.tensor([[[1.0], [0.5], [0.5]]])
    seen = []

    def replace(component, state, index):
        assert component == "recurrent_state"
        seen.append(state.item())
        return state * 4 if index == 1 else state

    result, final = hooks._delta_rule(
        x,
        x,
        x,
        torch.zeros_like(rate),
        rate,
        apply=replace,
        normalize=None,
        output_final_state=True,
    )
    assert seen == [1, 1, 2.5]
    assert result.flatten().tolist() == [1, 4, 2.5]
    assert final.item() == 2.5


def test_delta_matches_native_qwen4():
    torch = pytest.importorskip("torch")
    m = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    rng = torch.Generator().manual_seed(44)
    q, k = torch.randn(2, 2, 6, 2, 4, generator=rng)
    v = torch.randn(2, 6, 4, 3, generator=rng)
    g = -torch.rand(2, 6, 4, generator=rng)
    beta = torch.rand(2, 6, 4, generator=rng)
    args = {"output_final_state": True, "use_qk_l2norm_in_kernel": True}
    ref = m.torch_recurrent_gated_delta_rule(q, k, v, g, beta, **args)
    out = hooks._delta_rule(
        q, k, v, g, beta, **args, normalize=m.l2norm, apply=lambda c, x, t: x
    )
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    chunk = m.torch_chunk_gated_delta_rule(q, k, v, g, beta, **args)
    torch.testing.assert_close(out, chunk, rtol=1e-5, atol=1e-6)


def test_recurrent_lifetime():
    torch = pytest.importorskip("torch")
    m = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    cfg = m.Qwen4MoeTextConfig(
        hidden_size=16,
        num_hidden_layers=1,
        linear_num_value_heads=2,
        linear_num_key_heads=1,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    layer = torch.nn.Module()
    layer.linear_attn = m.Qwen4MoeTextGatedDeltaNet(cfg, 0).eval()
    original = layer.linear_attn.forward
    x = torch.randn(2, 5, 16, generator=torch.Generator().manual_seed(32))
    seen = []

    def suppress(name, state, index):
        seen.append(index)
        assert state.shape == (2, 1, 32)
        return torch.zeros_like(state) if index == 2 else state

    with torch.inference_mode():
        baseline = layer.linear_attn(x)
        with ExitStack() as ctx:
            hooks.install(ctx, layer, 0, {"recurrent_state"}, suppress, 2, 5)
            result = layer.linear_attn(x)
        assert seen == list(range(5))
        assert layer.linear_attn.forward == original
        torch.testing.assert_close(baseline[:, :2], result[:, :2], rtol=1e-5, atol=1e-6)
        assert not result[:, 2].count_nonzero()
        assert not torch.allclose(baseline[:, 3:], result[:, 3:])
        torch.testing.assert_close(baseline, layer.linear_attn(x), rtol=0, atol=0)
        with pytest.raises(RuntimeError, match="abort"), ExitStack() as ctx:
            hooks.install(ctx, layer, 0, {"recurrent_state"}, suppress, 2, 5)
            raise RuntimeError("abort")
        assert layer.linear_attn.forward == original


def test_site_lifecycle():
    torch = pytest.importorskip("torch")
    layer = torch.nn.Identity()
    layer.mlp = torch.nn.Module()
    layer.mlp.experts = torch.nn.Identity()
    layer.mlp.shared_expert = torch.nn.Identity()
    x = torch.ones(2, 3, 4)

    def replace(component, tensor):
        assert tensor.shape == x.shape
        return tensor * 2

    def attach(ctx):
        hooks.install(
            ctx,
            layer,
            7,
            {"residual_stream", "routed_expert", "shared_expert"},
            replace,
            2,
            3,
        )

    with ExitStack() as ctx:
        attach(ctx)
        for module in (layer.mlp.experts, layer.mlp.shared_expert):
            assert torch.equal(module(x.flatten(0, 1)), x.flatten(0, 1) * 2)
        assert torch.equal(layer(x), x * 2)
    with pytest.raises(ValueError, match="Unvisited"), ExitStack() as ctx:
        attach(ctx)
    with pytest.raises(ValueError, match="Repeated"), ExitStack() as ctx:
        attach(ctx)
        layer(layer(x))
    with pytest.raises(ValueError, match="Unexpected"), ExitStack() as ctx:
        attach(ctx)
        layer(x[0])
    assert torch.equal(layer(x), x)
    assert not any(m._forward_hooks for m in layer.modules())
