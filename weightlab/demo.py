"""Generate a small deterministic, synthetic stacked MoE checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file


def create(root: Path):
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(7)
    weights = {}
    for name, shape in [
        ("gate_proj", (3, 6, 4)),
        ("up_proj", (3, 6, 4)),
        ("down_proj", (3, 4, 6)),
    ]:
        weights[f"model.layers.0.mlp.experts.{name}.weight"] = rng.normal(
            0, 0.25, shape
        ).astype("float32")
    weights["model.layers.0.mlp.gate.weight"] = rng.normal(size=(3, 4)).astype(
        "float32"
    )
    save_file(weights, str(root / "model.safetensors"))
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "synthetic_moe",
                "hidden_size": 4,
                "num_hidden_layers": 1,
                "num_experts": 3,
                "moe_intermediate_size": 6,
                "hidden_act": "silu",
            }
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--report",
        action="store_true",
        help="Also inspect the generated router and print JSON",
    )
    args = parser.parse_args()
    create(args.directory)
    if args.report:
        from .checkpoint import Checkpoint
        from .mathops import spectrum, stats
        from .storage import Region, Selection

        cp = Checkpoint(args.directory)
        name = "model.layers.0.mlp.gate.weight"
        point = Selection(cp, Region(name=name, bounds=[[1, 2], [2, 3]])).report(0, 1)
        values = cp.read(name)
        print(
            json.dumps(
                {
                    "tensor": name,
                    "file": point["file"],
                    "stored_dtype": point["stored_dtype"],
                    "point": point["preview"][0],
                    "matrix": stats(values),
                    "spectrum": spectrum(values),
                },
                indent=2,
                allow_nan=False,
            )
        )
