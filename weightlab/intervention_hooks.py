"""Scoped decoder interventions for a single fixed-shape forward pass."""

import inspect
from types import FunctionType, MethodType

import torch


def _edit(apply, component, x, *position):
    y = apply(component, x, *position)
    if (
        not torch.is_tensor(y)
        or y.shape != x.shape
        or y.dtype != x.dtype
        or y.device != x.device
    ):
        raise ValueError(f"Invalid {component} replacement")
    return y


def _delta_rule(
    query,
    key,
    value,
    g,
    beta,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    *,
    apply,
    normalize,
    cu_seqlens=None,
    **kwargs,
):
    """Expose the post-update, pre-read state of Qwen4's FP32 Gated DeltaNet."""
    if cu_seqlens is not None or kwargs:
        raise ValueError("Expected an unpacked eager Qwen4 recurrence")
    batch, length, heads, width = key.shape
    value_heads, value_width = value.shape[-2:]
    if (
        query.shape != key.shape
        or value.shape[:2] != (batch, length)
        or g.shape != (batch, length, value_heads)
        or beta.shape != g.shape
        or value_heads % heads
    ):
        raise ValueError("Incompatible recurrent projection shapes")
    dtype = query.dtype
    if value_heads != heads:
        query = query.repeat_interleave(value_heads // heads, dim=2)
        key = key.repeat_interleave(value_heads // heads, dim=2)
    q, k, v, decay, rate = (
        x.transpose(1, 2).float().contiguous() for x in (query, key, value, g, beta)
    )
    if use_qk_l2norm_in_kernel:
        q = normalize(q, dim=-1, eps=1e-6)
        k = normalize(k, dim=-1, eps=1e-6)
    q = q / width**0.5
    shape = (batch, value_heads, width, value_width)
    state = v.new_zeros(shape) if initial_state is None else initial_state.to(v)
    if state.shape != shape:
        raise ValueError("Invalid initial recurrent state")
    output = torch.empty_like(v)
    for t in range(length):
        key_t = k[:, :, t, :, None]
        state = state * decay[:, :, t].exp()[..., None, None]
        prediction = (state * key_t).sum(dim=-2)
        correction = (v[:, :, t] - prediction) * rate[:, :, t, None]
        state = state + key_t * correction.unsqueeze(-2)
        flat = state.flatten(1).unsqueeze(1)
        state = _edit(apply, "recurrent_state", flat, t).reshape(shape)
        output[:, :, t] = (state * q[:, :, t, :, None]).sum(dim=-2)
    return output.transpose(1, 2).contiguous().to(dtype), (
        state if output_final_state else None
    )


def _instrument_delta(ctx, attention, apply, visit, batch, width):
    """Bind a private kernel to this instance without changing Transformers globals."""
    forward = inspect.unwrap(type(attention).forward)
    kernel = "torch_chunk_gated_delta_rule"
    if (
        type(attention).__name__ != "Qwen4MoeTextGatedDeltaNet"
        or not isinstance(forward, FunctionType)
        or kernel not in forward.__code__.co_names
        or "l2norm" not in forward.__globals__
        or "forward" in vars(attention)
    ):
        raise ValueError("Expected a compatible eager Qwen4 GatedDeltaNet layer")

    def instrument(query, key, value, **kwargs):
        if query.shape[:2] != (batch, width):
            raise ValueError("Unexpected recurrent input layout")
        visit("recurrent_state")
        return _delta_rule(
            query,
            key,
            value,
            normalize=forward.__globals__["l2norm"],
            apply=apply,
            **kwargs,
        )

    private = FunctionType(
        forward.__code__,
        {**forward.__globals__, kernel: instrument},
        forward.__name__,
        forward.__defaults__,
        forward.__closure__,
    )
    private.__kwdefaults__ = forward.__kwdefaults__
    attention.forward = MethodType(private, attention)
    ctx.callback(delattr, attention, "forward")


def install(ctx, layer, block, components, apply, batch, width):
    """Install one-shot hooks, validating that every requested site really ran."""
    if not components:
        return
    pending = set(components)

    def visit(component):
        if component not in pending:
            raise ValueError(f"Repeated {component} in block {block}")
        pending.remove(component)

    def verify(exc_type, exc, tb):
        if exc_type is None and pending:
            raise ValueError(
                f"Unvisited components in block {block}: {sorted(pending)}"
            )

    ctx.push(verify)

    def hook(component):
        def handle(module, args, output):
            visit(component)
            wrapped = isinstance(output, tuple)
            x = output[0] if wrapped and output else output
            if not torch.is_tensor(x) or not x.is_floating_point():
                raise ValueError(f"Expected floating {component} in block {block}")
            if (
                x.ndim == 2
                and component in ("routed_expert", "shared_expert")
                and x.shape[0] == batch * width
            ):
                sequence = x.reshape(batch, width, -1)
            elif x.ndim == 3 and x.shape[:2] == (batch, width):
                sequence = x
            else:
                raise ValueError(f"Unexpected {component} layout in block {block}")
            y = _edit(apply, component, sequence).reshape_as(x)
            return (y, *output[1:]) if wrapped else y

        return handle

    mlp = getattr(layer, "mlp", None)
    linear = getattr(layer, "linear_attn", None)
    sites = {
        "residual_stream": layer,
        "attention": next(
            (
                m
                for name in ("self_attn", "linear_attn", "attn", "attention")
                if isinstance((m := getattr(layer, name, None)), torch.nn.Module)
            ),
            None,
        ),
        "routed_expert": getattr(mlp, "experts", None),
        "shared_expert": getattr(mlp, "shared_expert", None),
        "recurrent_state": linear,
    }
    for component in sorted(components):
        module = sites.get(component)
        if not isinstance(module, torch.nn.Module):
            raise TypeError(f"Unsupported {component} in block {block}")
        if component == "recurrent_state":
            _instrument_delta(ctx, module, apply, visit, batch, width)
        else:
            ctx.callback(module.register_forward_hook(hook(component)).remove)
