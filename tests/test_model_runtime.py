import json

import pytest

from weightlab.checkpoint import Checkpoint
from weightlab.job_worker import main
from weightlab.jobs import Jobs


@pytest.fixture(params=["gpt2", "llama", "gpt_neox"])
def tiny(request, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    monkeypatch.setenv(
        "WEIGHTLAB_OPTIONS",
        json.dumps({"device": "cpu", "batch_size": 8, "threads": 1}),
    )
    root = tmp_path / request.param
    vocab = {
        k: i
        for i, k in enumerate(
            [
                "[UNK]",
                "[PAD]",
                "A",
                "B",
                "C",
                "D",
                "letter",
                "Answer",
                ".",
                "?",
                "a",
                "b",
                "c",
            ]
        )
    }
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = hf.PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]"
    )
    torch.manual_seed(5)
    args = {
        "vocab_size": len(vocab),
        "bos_token_id": 0,
        "eos_token_id": 0,
        "pad_token_id": 1,
    }
    if request.param == "gpt2":
        cfg = hf.GPT2Config(n_layer=2, n_embd=16, n_head=2, n_positions=256, **args)
        tensor = "mlp.c_proj.weight"
    else:
        cls = hf.LlamaConfig if request.param == "llama" else hf.GPTNeoXConfig
        cfg = cls(
            hidden_size=16,
            num_attention_heads=2,
            num_key_value_heads=2,
            intermediate_size=32,
            num_hidden_layers=3,
            max_position_embeddings=256,
            **args,
        )
        tensor = (
            "mlp.down_proj.weight"
            if request.param == "llama"
            else "mlp.dense_4h_to_h.weight"
        )
    model = hf.AutoModelForCausalLM.from_config(cfg)
    model.save_pretrained(root)
    fast.save_pretrained(root)
    return root, tensor, cfg.num_hidden_layers


def test_full_replay(tiny, tmp_path):
    root, tensor, depth = tiny
    cp = Checkpoint(root)
    before = cp.content_digest()
    info = Jobs(cp, tmp_path / "jobs", gpu=True).catalog()["experiments"]
    assert info["block_replay"]["block_range"] == [0, depth - 1]
    assert not info["router"]["enabled"]
    for i, edit in enumerate(
        [
            {"operation": "residual", "value": 1},
            {"tensor": tensor, "value": 0},
            {"operation": "residual", "scope": "last", "value": 0},
        ]
    ):
        dest = tmp_path / str(i)
        block = min(i, depth - 1)
        main(
            [
                root,
                dest,
                cp.identity,
                json.dumps(dict(kind="block_replay", count=3, block=block, **edit)),
            ]
        )
        report = json.loads((dest / "report.json").read_text())
        assert [t["block"] for t in report["trace"]] == list(range(block, depth))
        assert (report["summary"]["max_logit_delta"] == 0) == (i == 0)
    assert Checkpoint(root).content_digest() == before


def test_studies(tiny, tmp_path):
    root, _, _ = tiny
    for kind, settings in [
        ("contextual", {"pilot_count": 4}),
        (
            "confirm",
            {"development_per_domain": 4, "confirmation_per_domain": 4, "doses": [90]},
        ),
        ("reliability", {"reliability_per_family": 4}),
    ]:
        main(
            [
                root,
                tmp_path / kind,
                Checkpoint(root).identity,
                json.dumps(dict(kind=kind, **settings)),
            ]
        )
        data = json.loads((tmp_path / kind / "summary.json").read_text())
        assert data["intervention"]["operation"] == "residual"
