import json
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import load_file

from weightlab.model_studies import evaluate
from weightlab.swift_settings import Study


class FakeRuntime:
    depth = 3

    def __init__(self, tmp_path):
        self.cp = SimpleNamespace(identity="local", root=tmp_path / "model")
        self.options = Study(
            layer=1,
            factor=0.9,
            capture_layers=(0, 2),
            bypass_layers=(0, 2),
            pilot_count=4,
            development_per_domain=4,
            confirmation_per_domain=4,
            reliability_per_family=4,
            rotations=3,
            doses=(75, 90),
        )
        self.calls = []

    def run(self, prompts, plan=None, *, capture=()):
        self.calls.append(plan)
        assert all("<|im_start|>" not in p for p in prompts)
        value = 1 if plan is None else plan.value
        return {
            "logits": [[value, 0.95, 0, 0] for _ in prompts],
            "direct": ["3"] * len(prompts),
            "captures": {i: np.ones((len(prompts), 5), dtype="f") for i in capture},
        }


@pytest.mark.parametrize("kind", ["contextual", "confirm", "reliability"])
def test_studies(tmp_path, kind):
    rt = FakeRuntime(tmp_path)
    out = tmp_path / "output"
    result = evaluate(rt, kind, out)
    assert len(json.dumps(result)) < 12000
    assert json.loads((out / "summary.json").read_text())["checkpoint"] == "local"
    assert all(p is None or p.operation == "residual" for p in rt.calls)
    assert result["intervention"]["block"] == 1
    if kind == "contextual":
        assert result["changes"] == 4
        cap = load_file(out / "captures/inputs.safetensors")
        assert set(cap) == {f"block_input.{i}" for i in range(rt.depth)}
    elif kind == "confirm":
        assert result["n"] == 16 and result["rotation"] == 3
        assert result["results"]["target"]["changes"] == 16
        assert (out / "locked.json").is_file()
    else:
        assert result["dev"] == 8 and result["holdout"] == 16
        assert "bypass2" in result["conditions"]
    with pytest.raises(ValueError):
        evaluate(rt, kind, out)


def test_invalid_layer(tmp_path):
    rt = FakeRuntime(tmp_path)
    rt.depth = 1
    with pytest.raises(ValueError, match="decoder"):
        evaluate(rt, "contextual", tmp_path / "out")
    assert not rt.calls
