"""Optional eager PyTorch helpers for an existing, trusted inference process."""

import math
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def observe(module, *, feature=None, token=-1, factor=1.0, donor=None, max_calls=16):
    """Capture one [batch, hidden] row per call. Optionally intervene on that output.

    Use a fresh eval-mode forward pass per condition, disabling all caches.
    Supports tensor-valued [batch, sequence, hidden] modules only.
    """
    import torch

    if module.training or not 1 <= max_calls <= 256 or not math.isfinite(factor):
        raise ValueError("require eval mode, finite factor and 1..256 calls")
    rows = []

    def hook(_module, _args, out):
        if not torch.is_tensor(out) or out.ndim != 3 or not out.is_floating_point():
            raise ValueError(
                "choose a module returning a floating [batch, sequence, hidden] tensor"
            )
        if len(rows) >= max_calls or out.shape[0] * out.shape[2] * max_calls > 1048576:
            raise ValueError("capture limit reached")
        row = out[:, token, :]
        rows.append(row.detach().to(device="cpu", dtype=torch.float32, copy=True))
        if donor is None and factor == 1:
            return None
        if torch.is_grad_enabled():
            raise ValueError("use inference_mode for interventions")
        if feature is not None and not 0 <= feature < row.shape[1]:
            raise ValueError("invalid feature")
        src = row
        if donor is not None:
            if donor.shape != row.shape:
                raise ValueError("donor must match batch and hidden dimensions")
            src = donor.to(row)
        result = out.clone()
        col = slice(None) if feature is None else feature
        result[:, token, col] = src[:, col] * factor
        if not torch.isfinite(result[:, token, :]).all():
            raise ValueError("nonfinite intervention")
        return result

    handle = module.register_forward_hook(hook)
    try:
        yield rows
    finally:
        handle.remove()


def _projected_patch(row, source, factor, basis):
    """Replace the projection onto orthonormal rows, keeping the complement."""
    import torch

    if (
        not torch.is_tensor(basis)
        or not basis.is_floating_point()
        or basis.ndim != 2
        or basis.shape[1] != row.shape[1]
        or not 1 <= len(basis) <= min(128, row.shape[1])
        or basis.numel() > 1048576
    ):
        raise ValueError("require a bounded [directions, hidden] basis")
    # Keep low precision activations out of the projection and Gram check.
    dtype = torch.float64 if row.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=row.device.type, enabled=False):
        q = basis.to(device=row.device, dtype=dtype)
        if not torch.allclose(
            q @ q.T,
            torch.eye(len(q), device=q.device, dtype=dtype),
            rtol=0,
            atol=1e-5,
        ):
            raise ValueError("basis rows must be orthonormal")
        recipient = row.to(dtype)
        delta = source.to(dtype) * factor - recipient
        return (recipient + (delta @ q.T) @ q).to(row.dtype)


def intervention_run(
    module,
    forward,
    *,
    token=-1,
    features=None,
    donor=None,
    factor=1.0,
    call=0,
    output_index=None,
    basis=None,
    head=None,
    head_axis=2,
):
    """Run a trusted zero-argument inference callback, targeting one module invocation.

    Return (forward result, original selected row on CPU). Token selects a
    sequence position in [B,T,H] or one dispatch row in [N,H]. The full row
    is captured even when patching only selected hidden coordinates or a
    subspace. For explicit [B,T,heads,H] or [B,heads,T,H] outputs select a
    head and give its axis. Basis rows must be orthonormal in that row space.
    """
    import torch

    if (
        module.training
        or type(call) is not int
        or not 0 <= call < 256
        or type(token) is not int
    ):
        raise ValueError("require eval mode, integer token and call 0..255")
    if type(factor) not in (float, int) or not 0 <= factor <= 16:
        raise ValueError("require scale in [0,16]")
    if basis is not None and features is not None:
        raise ValueError("choose features or a basis, not both")
    if head is not None and (
        type(head) is not int or type(head_axis) is not int or head_axis not in (1, 2)
    ):
        raise ValueError("require an integer head and head_axis 1 or 2")
    if features is not None and (
        not isinstance(features, (list, tuple))
        or not 1 <= len(features) <= 65536
        or any(type(i) is not int or i < 0 for i in features)
        or len(set(features)) != len(features)
    ):
        raise ValueError("require distinct nonnegative feature indices")
    calls = 0
    original = None

    def token_view(out):
        if not torch.is_tensor(out) or not out.is_floating_point():
            raise ValueError("require floating module output")
        if head is not None:
            if out.ndim != 4 or not 0 <= head < out.shape[head_axis]:
                raise ValueError("invalid head in four-dimensional output")
            out = out.select(head_axis, head)
        if out.ndim not in (2, 3) or not -out.shape[-2] <= token < out.shape[-2]:
            raise ValueError("require valid token in [B,T,H] or [N,H]")
        return (out if out.ndim == 3 else out.unsqueeze(0))[:, token, :]

    def hook(_module, _args, output):
        nonlocal calls, original
        calls += 1
        if calls != call + 1:
            return None
        if output_index is not None:
            if (
                type(output) is not tuple
                or type(output_index) is not int
                or not 0 <= output_index < len(output)
            ):
                raise ValueError("invalid tuple output index")
            out = output[output_index]
        else:
            out = output
        row = token_view(out)
        if not 1 <= row.numel() <= 1048576 or not torch.isfinite(row).all():
            raise ValueError("require bounded finite activation")
        cols = slice(None) if features is None else list(features)
        if features is not None and max(features) >= row.shape[-1]:
            raise ValueError("feature outside hidden dimension")
        original = row.detach().to(device="cpu", copy=True)
        if donor is None and factor == 1 and basis is None:
            return None
        src = row
        if donor is not None:
            if (
                not torch.is_tensor(donor)
                or not donor.is_floating_point()
                or donor.shape != row.shape
            ):
                raise ValueError("require aligned floating donor")
            src = donor.to(row)
        result = out.clone()
        dest = token_view(result)
        if basis is not None:
            dest.copy_(_projected_patch(row, src, factor, basis))
        else:
            dest[:, cols] = src[:, cols] * factor
        if not torch.isfinite(dest).all():
            raise ValueError("nonfinite patch")
        if output_index is None:
            return result
        return output[:output_index] + (result,) + output[output_index + 1 :]

    handle = module.register_forward_hook(hook)
    try:
        with torch.inference_mode():
            result = forward()
        if original is None:
            raise ValueError("target invocation not observed")
        return result, original
    finally:
        handle.remove()


def patch_trial(
    module,
    item,
    donor_forward,
    recipient_forward,
    control_forward,
    *,
    token=-1,
    donor_token=None,
    control_token=None,
    features=None,
    basis=None,
    call=0,
    output_index=None,
    head=None,
    head_axis=2,
):
    """Collect one counterfactual_patch row from fresh zero-argument forwards.

    Each callback runs the model with caches disabled. The donor and recipient
    callbacks must return a scalar semantic margin. Only the activation from
    the unrelated matched control is used. Align semantic positions explicitly.
    """
    from .causal import PatchOutcome

    site = {
        "call": call,
        "output_index": output_index,
        "head": head,
        "head_axis": head_axis,
    }
    clean_pos = token if donor_token is None else donor_token
    control_pos = token if control_token is None else control_token
    clean, donor = intervention_run(module, donor_forward, token=clean_pos, **site)
    baseline, original = intervention_run(
        module, recipient_forward, token=token, **site
    )
    _, unrelated = intervention_run(module, control_forward, token=control_pos, **site)

    def score(forward, pos, source):
        margin, _ = intervention_run(
            module,
            forward,
            token=pos,
            donor=source,
            features=features,
            basis=basis,
            **site,
        )
        return margin

    return PatchOutcome(
        item=item,
        baseline=baseline,
        donor=clean,
        patched=score(recipient_forward, token, donor),
        control=score(recipient_forward, token, unrelated),
        identity=score(recipient_forward, token, original),
        reverse=score(donor_forward, clean_pos, original),
    ).model_dump()


def expert_trial(
    module,
    item,
    forward,
    *,
    selected,
    replacement=None,
    condition="all",
    weak_factor=0.0,
    strong_factor=1.5,
    token=-1,
    call=0,
    output_index=None,
):
    """Collect one expert_causal_contribution row at a verified dispatch site.

    The caller supplies routing status and an aligned replacement activation
    for a selected item. For an unselected item repeat the unhooked forward
    to measure drift without accidentally editing a different dispatch row.
    """
    import torch

    from .causal import ExpertOutcome

    if (
        module.training
        or type(selected) is not bool
        or selected != (replacement is not None)
    ):
        raise ValueError("use eval mode and supply replacement only for selected items")
    if (
        type(weak_factor) not in (float, int)
        or not 0 <= weak_factor < 1
        or type(strong_factor) not in (float, int)
        or not 1 < strong_factor <= 16
    ):
        raise ValueError("require weak_factor in [0,1) and strong_factor in (1,16]")

    def score(**edit):
        if not selected:
            with torch.inference_mode():
                return forward()
        margin, _ = intervention_run(
            module, forward, token=token, call=call, output_index=output_index, **edit
        )
        return margin

    return ExpertOutcome(
        item=item,
        condition=condition,
        selected=selected,
        baseline=score(),
        weakened=score(factor=weak_factor),
        strengthened=score(factor=strong_factor),
        control=score(donor=replacement),
    ).model_dump()


def save_captures(directory, **groups):
    """Write a fresh SafeTensors directory with one named tensor per capture group."""
    import torch
    from safetensors.numpy import save_file

    arrays = {name: torch.cat(rows, dim=0).numpy() for name, rows in groups.items()}
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    save_file(arrays, str(root / "captures.safetensors"))
