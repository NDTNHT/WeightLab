import csv
import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from weightlab.expert_scan import EMBED, PREFIX, membership, neighbors, scan


@pytest.mark.parametrize("k", [1, 2, 4])
@pytest.mark.parametrize("factor", [0, 0.5, 0.9])
def test_against_individual_sorts(k, factor):
    x = np.random.default_rng(8).integers(-8, 5, (90, 5)).astype(float)
    rank = np.argsort(-x, kind="stable")
    old, new, changes = membership(x, rank, k, factor)
    for i in range(5):
        y = x.copy()
        y[:, i] *= factor
        a = rank[:, :k]
        b = np.argsort(-y, kind="stable")[:, :k]
        assert old[i] == (a == i).sum() and new[i] == (b == i).sum()
        assert changes[i] == np.any(np.sort(a) != np.sort(b), axis=1).sum()


def test_zero_profiles():
    assert list(neighbors(np.array([[1, 0], [0, 0], [2, 0]]))) == [
        (2, 1.0),
        (None, None),
        (0, 1.0),
    ]


@pytest.fixture
def model(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    cfg = {
        "num_hidden_layers": 1,
        "num_experts": 3,
        "hidden_size": 2,
        "moe_intermediate_size": 1,
        "num_experts_per_tok": 1,
    }
    (root / "config.json").write_text(json.dumps(cfg))
    base = PREFIX.format(0)
    data = {
        EMBED: np.eye(2, dtype=np.float32),
        base + "gate.weight": np.array([[2, 0], [1, 1], [0, 2]], np.float32),
        base + "experts.gate_up_proj": np.array(
            [[[3, 4], [0, 2]], [[6, 8], [1, 2]], [[0, 1], [3, 2]]], np.float32
        ),
        base + "experts.down_proj": np.ones((3, 2, 1), np.float32),
    }
    save_file(data, str(root / "model.safetensors"))
    return root, tmp_path / "out", data


def test_roundtrip(model):
    root, out, _ = model
    result = scan(root, out, count=1, factor=0.25)
    assert json.loads((out / "report.json").read_text()) == result
    r = result["candidates_by_screen_changes"][0]
    assert r["expert"] == 0 and r["screen_changes"] == 1 and not r["repeat_changes"]
    assert (
        r["gate_norm"] == 5
        and r["up_norm"] == 2
        and r["down_norm"] == pytest.approx(2**0.5)
    )
    assert r["gate_peer"] == 1 and r["gate_profile_cosine"] == pytest.approx(1)
    assert (
        len(list(csv.DictReader((out / "experts.csv").read_text().splitlines()))) == 3
    )
    with pytest.raises(ValueError):
        scan(root, out, count=1, factor=0.9)


@pytest.mark.parametrize("bad", ["nested", "shape", "nan", "window"])
def test_invalid(model, bad):
    root, out, data = model
    name = PREFIX.format(0) + "experts.down_proj"
    if bad == "nested":
        out = root / "oops"
    if bad == "shape":
        data[name] = data[name][:1]
    if bad == "nan":
        data[name][0, 0, 0] = np.nan
    save_file(data, str(root / "model.safetensors"))
    with pytest.raises(ValueError):
        scan(root, out, count=2 if bad == "window" else 1, factor=0.9)
    assert not out.exists()


def test_flat_text_stack(model):
    root, out, data = model
    save_file(
        {
            name.replace("model.language_model.", "model."): arr
            for name, arr in data.items()
        },
        str(root / "model.safetensors"),
    )
    assert scan(root, out, count=1, factor=0.9)["positions"] == 3
