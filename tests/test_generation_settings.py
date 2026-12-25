"""Check greedy stop policies independently of checkpoint loading."""

import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from weightlab.generation_settings import GenerationSettings, resolve_generation


def settings(root, **kwargs):
    return resolve_generation(
        SimpleNamespace(root=root),
        GenerationSettings(**kwargs),
        SimpleNamespace(eos_token_id=1, pad_token_id=0),
        SimpleNamespace(eos_token_id=2, pad_token_id=3),
        8,
        4,
    )


def test_resolve_stop_defaults(tmp_path):
    initial = settings(tmp_path)
    assert (initial.eos, initial.pad) == ({1}, 0)
    path = tmp_path / "generation_config.json"
    path.write_text(
        json.dumps({"eos_token_id": [4, 5], "pad_token_id": 6, "do_sample": True})
    )
    local = settings(tmp_path, stop_token_ids=[5, 6, 6])
    assert (local.eos, local.stop, local.pad) == ({4, 5}, {6}, 6)
    assert local.report["strategy"] == "greedy"
    assert local.report["eos_source"] == "generation_config.json"
    explicit = settings(tmp_path, eos_token_ids=[], stop_token_ids=[4], pad_token_id=0)
    assert (explicit.eos, explicit.stop, explicit.pad) == (set(), {4}, 0)
    path.write_text('{"eos_token_id":0}')
    scalar = settings(tmp_path)
    assert scalar.eos == {0}
    assert (
        scalar.report["generation_config_sha256"]
        != local.report["generation_config_sha256"]
    )


def test_tokenizer_and_pad_fallback(tmp_path):
    cp = SimpleNamespace(root=tmp_path)
    tok = SimpleNamespace(eos_token_id=3)
    setting = resolve_generation(cp, GenerationSettings(), object(), tok, 4, None)
    assert (setting.eos, setting.pad) == ({3}, 3)


@pytest.mark.parametrize(
    "raw",
    [
        "{",
        "[]",
        '{"eos_token_id":true}',
        '{"eos_token_id":[1,8]}',
        '{"pad_token_id":-1}',
    ],
)
def test_invalid_config(tmp_path, raw):
    (tmp_path / "generation_config.json").write_text(raw)
    with pytest.raises((TypeError, ValueError)):
        settings(tmp_path)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"stop_token_ids": [False]},
        {"pad_token_id": -1},
        {"eos_token_ids": [1.0]},
        {"min_new_tokens": -1},
    ],
)
def test_strict_ids(kwargs):
    with pytest.raises(ValidationError):
        GenerationSettings(**kwargs)


def test_mask_before_minimum(tmp_path):
    torch = pytest.importorskip("torch")
    policy = settings(tmp_path, eos_token_ids=[7], stop_token_ids=[6], min_new_tokens=2)
    scores = torch.arange(8, dtype=torch.float32).repeat(2, 1)
    for step in (0, 1):
        assert policy.mask(scores, step).argmax(dim=1).tolist() == [5, 5]
    assert policy.mask(scores, 2).argmax(dim=1).tolist() == [7, 7]
    with pytest.raises(ValueError, match="margin"):
        settings(tmp_path, stop_token_ids=list(range(7)), min_new_tokens=2)
