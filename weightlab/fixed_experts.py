"""Instance-local fixed-size projections for streamed Qwen4 routed experts."""

from functools import partial

import torch
from torch.nn import functional as F


def _fixed_forward(self, hidden_states, top_k_index, top_k_weights, *, rows):
    """Match eager expert, top-k slot and token order. Index num_experts marks a masked route."""
    if (
        hidden_states.ndim != 2
        or top_k_index.ndim != 2
        or top_k_index.shape != top_k_weights.shape
        or top_k_index.size(0) != hidden_states.size(0)
        or top_k_index.dtype != torch.long
    ):
        raise ValueError("Unexpected Qwen4 expert routing layout")
    result = torch.zeros_like(hidden_states)
    ordered, positions = top_k_index.T.flatten().sort(stable=True)
    experts, counts = ordered.unique_consecutive(return_counts=True)
    offset = 0
    for expert, count in zip(experts.tolist(), counts.tolist(), strict=True):
        if expert == self.num_experts:
            continue
        if not 0 <= expert < self.num_experts:
            raise ValueError("Invalid Qwen4 expert index")
        for chunk in positions[offset : offset + count].split(rows):
            slot = chunk // hidden_states.size(0)
            token = chunk % hidden_states.size(0)
            n = chunk.numel()
            x = hidden_states[token]
            if n < rows:
                x = F.pad(x, (0, 0, 0, rows - n))
            gate, up = F.linear(x, self.gate_up_proj[expert]).chunk(2, dim=-1)
            out = F.linear(self.act_fn(gate) * up, self.down_proj[expert])
            weighted = out[:n] * top_k_weights[token, slot, None]
            result.index_add_(0, token, weighted.to(result.dtype))
        offset += count
    return result


def install_fixed_experts(ctx, layer, rows):
    """Keep the module and its hooks intact and restore forward on stack exit."""
    experts = getattr(getattr(layer, "mlp", None), "experts", None)
    if (
        type(experts).__name__ != "Qwen4MoeTextExperts"
        or "forward" in vars(experts)
        or not callable(getattr(experts, "act_fn", None))
        or not torch.is_tensor(getattr(experts, "gate_up_proj", None))
        or not torch.is_tensor(getattr(experts, "down_proj", None))
        or experts.down_proj.ndim != 3
    ):
        raise ValueError("Expected compatible eager Qwen4 routed experts")
    count, hidden, inner = experts.down_proj.shape
    if count != getattr(experts, "num_experts", None) or experts.gate_up_proj.shape != (
        count,
        2 * inner,
        hidden,
    ):
        raise ValueError("Incompatible Qwen4 expert projections")
    experts.forward = partial(_fixed_forward, experts, rows=rows)
    ctx.callback(delattr, experts, "forward")
