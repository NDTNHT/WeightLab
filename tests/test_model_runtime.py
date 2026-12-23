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
    info = Jobs(tmp_path / "jobs").catalog(cp)["experiments"]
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
                json.dumps(dict(kind=kind, layer=0, factor=0.85, **settings)),
            ]
        )
        data = json.loads((tmp_path / kind / "summary.json").read_text())
        assert data["intervention"]["operation"] == "residual"


def test_custom_filename_ignores_pickle(tiny, tmp_path):
    root, _, _ = tiny
    (shard,) = root.glob("*.safetensors")
    shard.rename(root / "unrelated-name.safetensors")
    (root / "pytorch_model.bin").write_bytes(b"invalid pickle")
    main(
        [
            root,
            tmp_path / "custom",
            Checkpoint(root).identity,
            json.dumps(
                {
                    "kind": "block_replay",
                    "count": 2,
                    "operation": "residual",
                    "block": 0,
                    "value": 1,
                }
            ),
        ]
    )
    assert (tmp_path / "custom" / "report.json").exists()


def test_one_stdio_session(tiny, tmp_path):
    import asyncio
    import os
    import sys
    from pathlib import Path

    import numpy as np
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from safetensors.numpy import save_file

    dense, _, _ = tiny
    raw = tmp_path / "raw.safetensors"
    save_file({"x": np.eye(2)}, raw)
    moe = tmp_path / "moe"
    moe.mkdir()
    rng = np.random.default_rng(32)
    prefix = "model.layers.0.mlp."
    save_file(
        {
            n: rng.normal(size=shape).astype("f")
            for n, shape in {
                "model.embed_tokens.weight": (520, 3),
                prefix + "gate.weight": (4, 3),
                prefix + "experts.gate_up_proj": (4, 4, 3),
                prefix + "experts.down_proj": (4, 3, 2),
            }.items()
        },
        moe / "model.safetensors",
    )
    (moe / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": 1,
                "num_experts_per_tok": 3,
                "num_experts": 4,
                "hidden_size": 3,
                "moe_intermediate_size": 2,
            }
        )
    )
    swift = tmp_path / "synthetic"
    swift.mkdir()
    shard = swift / "synthetic.safetensors"
    save_file(
        {
            k: np.ones((3, 6), dtype="f")
            for k in (
                "model.language_model.embed_tokens.weight",
                "lm_head.weight",
                "model.language_model.layers.0.mlp.gate.weight",
                "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight",
            )
        },
        shard,
    )
    (swift / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "text_config": {
                    "num_hidden_layers": 1,
                    "ple_layer_ids": [1],
                    "vocab_size": 3,
                    "hidden_size": 6,
                },
            }
        )
    )
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-I",
            "-B",
            "-m",
            "weightlab.server",
            "--db",
            str(tmp_path / "db"),
            "--jobs-dir",
            str(tmp_path / "jobs"),
        ],
        env={
            k: os.environ[k]
            for k in ("PYTHONPATH", "WEIGHTLAB_OPTIONS", "HF_HUB_OFFLINE")
            if k in os.environ
        },
    )

    async def exercise():
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            names = [tool.name for tool in (await client.list_tools()).tools]
            assert len(set(names)) == 47
            print("tools", names)

            async def call(path, name, **kw):
                reply = await client.call_tool(name, dict(target_path=str(path), **kw))
                assert not reply.isError, reply.content
                return reply.structuredContent

            def unsupported(result):
                assert (
                    result["supported"] is False
                    and result["missing_requirements"]
                    and result["unsupported_reason"]
                ), result

            async def finish(path, job):
                async with asyncio.timeout(120):
                    while job["status"] == "running":
                        await asyncio.sleep(0.2)
                        job = await call(path, "job_status", job_id=job["job_id"])
                assert job["status"] == "completed", job
                return job

            assert not (tmp_path / "config.json").exists()
            assert (await call(raw, "matrix_stats", matrix={"name": "x"}))[
                "elements"
            ] == 4
            plan = {"operation": "residual", "block": 0, "value": 1, "count": 2}
            unsupported(await call(raw, "block_replay", plan=plan))
            summary = await call(dense, "checkpoint_summary")
            assert summary["capabilities"]["block_replay"]["supported"]
            for kind in ("router", "scan", "functional"):
                unsupported(summary["capabilities"][kind])
                unsupported(await call(dense, "job_start", kind=kind))
            probabilities = [[0.1, 0.2, 0.3, 0.4]]
            unsupported(
                await call(dense, "routing_summary", probabilities=probabilities, k=3)
            )
            matrix = {"name": next(iter(Checkpoint(dense).tensors))}
            denied = await call(
                dense,
                "expert_replay",
                gate=matrix,
                up=matrix,
                down=matrix,
                inputs=[[1]],
            )
            unsupported(denied)
            assert "Missing MoE" in denied["unsupported_reason"]
            assert (await call(moe, "routing_summary", probabilities=probabilities))[
                "k"
            ] == 3
            job = await finish(dense, await call(dense, "block_replay", plan=plan))
            assert job["result"]["summary"]["max_logit_delta"] == 0
            capture = await finish(
                dense,
                await call(
                    dense,
                    "job_start",
                    kind="contextual",
                    options={"layer": 0, "factor": 0.9, "pilot_count": 4},
                ),
            )
            assert (
                capture["result"]["summary"]["capture_kind"]
                == "last-token decoder block inputs"
            )
            options = {"layers": [0], "expert": 0, "factor": 0.9}
            for path in (dense, moe):
                unsupported(
                    await call(
                        path,
                        "job_start",
                        kind="functional",
                        options=options,
                        capture_job_id=capture["job_id"],
                    )
                )
            captures = str(Path(capture["output"]) / "captures")
            block = {"name": "block_input.0"}
            unsupported(
                await call(
                    moe,
                    "analyze_capture",
                    analysis="routing",
                    observed=block,
                    captures_path=captures,
                )
            )
            weight = {"name": prefix + "gate.weight"}
            unsupported(
                await call(
                    moe,
                    "expert_replay",
                    inputs=block,
                    gate=weight,
                    up=weight,
                    down=weight,
                    captures_path=captures,
                )
            )
            assert (await call(moe, "checkpoint_summary"))["architecture"][
                "num_experts_per_tok"
            ] == 3
            router = await finish(
                moe,
                await call(
                    moe,
                    "job_start",
                    kind="router",
                    options={"layer": 0, "expert": 0, "factor": 0.9, "count": 4},
                ),
            )
            assert router["result"]["summary"]["top_k"] == 3
            replay = await finish(
                moe, await call(moe, "job_start", kind="functional", options=options)
            )
            assert replay["result"]["summary"]["start"] == 512

            async def signature():
                summary = await call(swift, "checkpoint_summary")
                assert (
                    summary["capabilities"]["block_replay"]["backend"] == "qwen4_stream"
                )
                return summary["layout_identity"], (
                    await call(swift, "checkpoint_digest")
                )["content_sha256"]

            before = await signature()
            stamp = shard.stat()
            os.utime(shard, ns=(stamp.st_atime_ns, stamp.st_mtime_ns - 2000000000))
            assert shard.stat().st_mtime_ns != stamp.st_mtime_ns
            assert before == await signature()
            assert (await call(raw, "checkpoint_summary"))["tensors"] == 1
            assert names == [tool.name for tool in (await client.list_tools()).tools]

    asyncio.run(exercise())
