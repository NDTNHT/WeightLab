import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from weightlab.checkpoint import Checkpoint
from weightlab.runner import replay


@pytest.fixture
def args(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    save_file(
        {
            "gate": np.array([[2, 0], [1, 1], [0, 2]], np.float32),
            "emb": np.eye(2, dtype=np.float32),
        },
        str(root / "weights.safetensors"),
    )
    return {
        "root": root,
        "output": tmp_path / "out",
        "router": "gate",
        "embedding": "emb",
        "tokens": [0, 1],
        "controls": 2,
        "expert": 0,
        "top_k": 1,
        "factor": 0.25,
    }


def test_reject_output_under_checkpoint(args):
    nested = args["root"] / "result"
    with pytest.raises(ValueError, match="outside checkpoint"):
        replay(**(args | {"output": nested}))
    assert not nested.exists()


def test_replay(args, tmp_path):
    a = replay(**args)
    assert a["target"]["changed_sets"] == 1
    assert a["target"]["baseline_selections"] == 1
    assert a["target"]["edited_selections"] == 0
    assert sum(c["baseline_selections"] for c in a["controls"]) == 1
    assert a["edited_top_k"] == [[1], [2]]
    assert a["experiment"]["outcomes"]["grades"]["0"]["edited"] is False
    assert all(c["weight_delta_l2"] == pytest.approx(1.5) for c in a["controls"])
    assert json.loads((args["output"] / "report.json").read_text())["spec"] == a["spec"]
    np.testing.assert_allclose(
        Checkpoint(args["output"] / "captures").region("edited"),
        [[0.5, 1, 0], [0, 1, 2]],
    )
    assert (
        replay(**(args | {"output": tmp_path / "again"}))["controls"] == a["controls"]
    )
    with pytest.raises(ValueError):
        replay(**args)


@pytest.mark.parametrize(
    "bad",
    [
        {"tokens": [0, 0]},
        {"tokens": [-1]},
        {"factor": 1},
        {"router": "missing"},
        {"controls": 3},
        {"top_k": 3},
    ],
)
def test_invalid(args, bad):
    with pytest.raises(ValueError):
        replay(**(args | bad))
    assert not args["output"].exists()


@pytest.mark.parametrize(
    "config",
    [
        {"num_experts_per_tok": 2},
        {"text_config": {"num_experts_per_tok": 2}, "top_k": 1},
        {"router_top_k": 2},
    ],
)
def test_top_k_from_checkpoint(args, config):
    (args["root"] / "config.json").write_text(json.dumps(config))
    del args["top_k"]
    assert replay(**args)["spec"]["top_k"] == 2


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"top_k": 1},
        {"num_experts_per_tok": True},
        {"num_experts_per_tok": 3},
        {"num_experts_per_tok": 2, "moe_top_k": 1},
    ],
)
def test_explicit_top_k_required(args, config):
    (args["root"] / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError):
        replay(**(args | {"top_k": None}))
    assert not args["output"].exists()
    assert replay(**args)["spec"]["top_k"] == 1
