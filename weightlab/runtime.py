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
):
    """Run a trusted zero-argument inference callback, targeting one module invocation.

    Return (forward result, original selected row on CPU). Token selects a
    sequence position in [B,T,H] or one dispatch row in [N,H]. The full row
    is captured even when patching only selected hidden coordinates.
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
    if features is not None and (
        not isinstance(features, (list, tuple))
        or not 1 <= len(features) <= 65536
        or any(type(i) is not int or i < 0 for i in features)
        or len(set(features)) != len(features)
    ):
        raise ValueError("require distinct nonnegative feature indices")
    calls = 0
    original = None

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
        if (
            not torch.is_tensor(out)
            or not out.is_floating_point()
            or out.ndim not in (2, 3)
            or not -out.shape[-2] <= token < out.shape[-2]
        ):
            raise ValueError("require valid token in floating [B,T,H] or [N,H]")
        view = out if out.ndim == 3 else out.unsqueeze(0)
        row = view[:, token, :]
        if not 1 <= row.numel() <= 1048576 or not torch.isfinite(row).all():
            raise ValueError("require bounded finite activation")
        cols = slice(None) if features is None else list(features)
        if features is not None and max(features) >= row.shape[-1]:
            raise ValueError("feature outside hidden dimension")
        original = row.detach().to(device="cpu", copy=True)
        if donor is None and factor == 1:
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
        dest = result if out.ndim == 3 else result.unsqueeze(0)
        dest[:, token, cols] = src[:, cols] * factor
        if not torch.isfinite(dest[:, token, :]).all():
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


def save_captures(directory, **groups):
    """Write a fresh SafeTensors directory with one named tensor per capture group."""
    import torch
    from safetensors.numpy import save_file

    arrays = {name: torch.cat(rows, dim=0).numpy() for name, rows in groups.items()}
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    save_file(arrays, str(root / "captures.safetensors"))
