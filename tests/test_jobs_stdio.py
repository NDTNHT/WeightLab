"""Run the same stdio client as the standalone Swift check, without a GPU."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file


def test_jobs_stdio(tmp_path):
    root = tmp_path / "tiny Swift"
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps({"text_config": {"num_experts_per_tok": 3}}), encoding="utf-8"
    )
    rng = np.random.default_rng(42)
    router = "model.language_model.layers.0.mlp.gate.weight"
    embedding = "model.language_model.embed_tokens.weight"
    save_file(
        {
            router: rng.standard_normal((16, 4), dtype=np.float32),
            embedding: rng.standard_normal((32, 4), dtype=np.float32),
        },
        str(root / "model.safetensors"),
    )
    work = tmp_path / "work"
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_mcp_jobs.py"
    subprocess.run(
        [sys.executable, str(script), "--root", str(root), "--work", str(work)],
        check=True,
        timeout=180,
    )
    (report,) = (work / "jobs").rglob("report.json")
    spec = json.loads(report.read_text(encoding="utf-8"))["spec"]
    assert spec["router"] == router
    assert spec["top_k"] == 3
    assert spec["embedding"] == embedding
    assert len(spec["tokens"]) == 4
