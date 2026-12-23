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


def save_captures(directory, **groups):
    """Write a fresh SafeTensors directory with one named tensor per capture group."""
    import torch
    from safetensors.numpy import save_file

    arrays = {name: torch.cat(rows, dim=0).numpy() for name, rows in groups.items()}
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    save_file(arrays, str(root / "captures.safetensors"))
