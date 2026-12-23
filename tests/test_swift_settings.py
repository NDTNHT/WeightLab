from types import SimpleNamespace

import numpy as np
import pytest

from weightlab.checkpoint import MAX_ELEMENTS
from weightlab.confirm import bank
from weightlab.mathops import _array
from weightlab.reliability import items, summarize
from weightlab.swift_settings import Study, ple_layout, resolve, single_tokens


def test_explicit_intervention(monkeypatch):
    monkeypatch.setenv(
        "WEIGHTLAB_OPTIONS",
        '{"layer":1,"expert":4,"factor":0.3,"device":"cpu","threads":2}',
    )
    runtime = resolve(3, "transformers", resolve_device=False)
    assert runtime.layer is runtime.factor is runtime.expert is None
    assert runtime.device == "cpu" and runtime.threads == 2
    assert runtime.capture_layers == runtime.bypass_layers == ()
    with pytest.raises(ValueError, match="layer, factor"):
        resolve(3, "transformers", {}, resolve_device=False)
    params = {"layer": 2, "factor": 0.8}
    with pytest.raises(ValueError, match="expert"):
        resolve(3, "qwen4_stream", params, resolve_device=False)
    with pytest.raises(ValueError, match="expert"):
        resolve(3, "transformers", dict(params, expert=1), resolve_device=False)
    with pytest.raises(ValueError, match="decoder"):
        resolve(2, "transformers", params, resolve_device=False)
    opts = resolve(
        3,
        "qwen4_stream",
        dict(params, expert=0, capture_layers=[1]),
        resolve_device=False,
    )
    assert opts.observed(SimpleNamespace(num_hidden_layers=3, num_experts=5)) == {1, 2}
    with pytest.raises(ValueError):
        opts.observed(SimpleNamespace(num_hidden_layers=2, num_experts=5))


def test_padding_and_tokenizer(tmp_path):
    opts = Study(max_length=4, pad_to=None)
    c = SimpleNamespace(pad_token_id=None, eos_token_id=7, vocab_size=9)
    tok = SimpleNamespace(padding=None)
    assert opts.pad([[1], [2, 3]], c, tok) == ([[1, 7], [2, 3]], [0, 1])
    tok.padding = {"pad_id": 0}
    assert opts.pad([[1], [2, 3]], c, tok)[0][0] == [1, 0]
    with pytest.raises(ValueError):
        opts.pad([[1] * 5], c, tok)
    path = tmp_path / "tokenizer.json"
    path.touch()
    assert opts.tokenizer_file(tmp_path) == path
    with pytest.raises(ValueError):
        Study(tokenizer="../outside").tokenizer_file(tmp_path)


def test_token_validation():
    tok = SimpleNamespace(
        encode=lambda s, **kwargs: SimpleNamespace(ids=[4] if s == "</think>" else [1])
    )
    with pytest.raises(ValueError):
        single_tokens(tok)
    with pytest.raises(ValueError):
        Study().encode(tok, ["prompt"])


def test_shards():
    parts = {f"p.shard_{i}.weight": SimpleNamespace(shape=(7, 3)) for i in (1, 0)}
    assert ple_layout(parts, "p.", 2, (14, 3)) == (sorted(parts), 7, 3)
    with pytest.raises(ValueError):
        ple_layout(parts, "p.", 2, (14, 4))
    parts["p.shard_2.weight"] = parts.pop("p.shard_1.weight")
    with pytest.raises(ValueError):
        ple_layout(parts, "p.", 2, (14, 3))


def test_subsets():
    dev, test = bank(development_per_domain=4, confirmation_per_domain=8)
    assert len(dev) == 16 and len(test) == 32
    rows = items(4)
    x = np.eye(4)[[r["key"] for r in rows]]
    scores = {f"order{i}": np.roll(x, -i, axis=1) for i in range(4)}
    scores["global"] = x
    result = summarize(
        {
            "per_family": 4,
            "items": rows,
            "scores": scores,
            "direct": ["?"] * len(rows),
            "lens": [x],
        }
    )
    assert result["dev"] == 8 and result["holdout"] == 16


def test_matrix_limit():
    with pytest.raises(ValueError):
        _array(np.broadcast_to(0, (1, MAX_ELEMENTS + 1)))
