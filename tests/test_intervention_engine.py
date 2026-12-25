"""Numerical and public protocol checks, including a tokenizer without A-D labels."""

import asyncio
import json
import os
import sys

import pytest

from weightlab.checkpoint import Checkpoint
from weightlab.intervention_plan import GenerationPlan, InvariancePlan, PatchPlan


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    monkeypatch.setenv("WEIGHTLAB_OPTIONS", '{"device":"cpu","threads":1}')
    root = tmp_path / "lm"
    tokens = ["[UNK]", "[PAD]", "(", ")", "two", "six", "five", "seven", "plus", "one"]
    tok = Tokenizer(
        models.WordLevel(dict(zip(tokens, range(len(tokens)))), unk_token="[UNK]")
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = hf.PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]"
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(72)
        config = hf.GPT2Config(
            n_layer=3,
            n_head=2,
            n_embd=16,
            n_positions=64,
            vocab_size=len(tokens),
            pad_token_id=1,
            bos_token_id=None,
            eos_token_id=None,
        )
        config._attn_implementation = "eager"
        model = hf.GPT2LMHeadModel(config).eval()
    model.save_pretrained(root)
    fast.save_pretrained(root)
    return Checkpoint(root), model, fast


def run(fixture, tmp_path, plan):
    from weightlab.intervention_engine import evaluate

    rows = []
    cp = fixture[0]
    before = cp.content_digest()
    summary = evaluate(cp, tmp_path / "job", plan.operation, plan, rows.append)
    assert before == Checkpoint(cp.root).content_digest()
    assert (tmp_path / "job").exists() == plan.persistent
    return rows, summary


def test_patch_numeric(fixture, tmp_path):
    import torch

    _cp, model, tok = fixture
    site = {
        "component": "residual_stream",
        "block": 0,
        "position": "closing_parenthesis",
        "intervention": "interpolate",
        "strength": 0.25,
        "basis": [[2.0, *([0.0] * 15)]],
    }
    plan = PatchPlan(
        recipient="(two) plus five",
        donor="(seven plus six) plus one",
        interventions=[site],
        max_new_tokens=3,
        pad_to=10,
    )
    rows, summary = run(fixture, tmp_path, plan)
    assert summary["identity_failures"] == 0 and summary["decisions"] == 18
    runs = rows[0]["runs"]
    with torch.inference_mode():

        def native(text):
            return model(
                input_ids=torch.tensor([tok.encode(text, add_special_tokens=False)]),
                output_hidden_states=True,
                use_cache=False,
            )

        ref = native(plan.recipient)
        other = native(plan.donor)
        x = ref.hidden_states[1][0, 2, 0]
        y = other.hidden_states[1][0, 4, 0]
        delta = (y - x) * 0.25

        def patch(module, args, out):
            h = out[0] if isinstance(out, tuple) else out
            h[0, 2, 0] += delta

        handle = model.transformer.h[0].register_forward_hook(patch)
        edited = native(plan.recipient)
        handle.remove()
        for name, expected in (("baseline", ref), ("edited", edited)):
            scores = expected.logits[0, -1].topk(2)
            assert runs[name]["token_ids"][0] == int(scores.indices[0])
            assert runs[name]["margins"][0] == pytest.approx(
                float(scores.values[0] - scores.values[1]), abs=1e-6
            )
        for name in ("random_norm", "reverse", "edited"):
            assert runs[name]["edits"][0]["delta_l2"] == pytest.approx(
                float(delta.abs()), abs=1e-7
            )
        assert runs["identity"]["token_ids"] == runs["baseline"]["token_ids"]
        assert runs["identity"]["edits"][0]["delta_l2"] == 0
        assert runs["reverse"]["edits"][0]["position"] == 4
    assert run(fixture, tmp_path, plan)[0] == rows


def test_multi_site_and_weights(fixture, tmp_path):
    plan = GenerationPlan(
        prompts=["two", "six plus seven", "five"],
        batch_size=2,
        max_new_tokens=4,
        interventions=[
            {"block": 0, "component": "attention", "intervention": "suppress"},
            {"block": 2, "intervention": "suppress"},
        ],
        weights=[
            {"block": 1, "tensor": "mlp.c_proj.weight", "value": 0, "operation": "set"}
        ],
        persistent=True,
    )
    rows, summary = run(fixture, tmp_path, plan)
    assert len(rows) == 3 and summary["width"] == 6
    assert [
        json.loads(line)
        for line in (tmp_path / "job" / "answers.jsonl").read_text().splitlines()
    ] == rows
    for row in rows:
        edited = row["runs"]["edited"]
        assert [e["block"] for e in edited["edits"]] == [0, 1, 2]
        assert all(e["delta_l2"] > 0 for e in edited["edits"])
        assert len(edited["margins"]) == len(edited["token_ids"]) == 4
        assert edited["margins"][0] == 0 and edited["token_ids"][0] == 0
        assert edited["edits"][-1]["position"] == len(row["input_ids"]) - 1
        assert any(margin > 0 for margin in edited["margins"][1:])


def test_invariance(fixture, tmp_path):
    import torch

    from weightlab.intervention_engine import compare

    plan = InvariancePlan(
        prompt="two plus five",
        atol=1e-6,
        neighbor="six",
        suffix="seven",
        interventions=[{"block": 1, "intervention": "suppress"}],
    )
    rows, summary = run(fixture, tmp_path, plan)
    assert summary["passed"], rows
    assert rows[0]["intervention_effect"]["first_divergent_block"] == 1
    reference = {i: torch.zeros(1, 3, 1) for i in range(3)}
    scores = torch.tensor([[1.0, 0.0]])
    changed = {i: x.clone() for i, x in reference.items()}
    changed[2][0, 1, 0] = 0.01
    assert (
        compare((reference, scores), (changed, scores), 0, 0, 2, plan)[
            "first_divergent_block"
        ]
        == 2
    )
    assert compare(
        (reference, scores),
        (changed, scores),
        0,
        0,
        2,
        plan.model_copy(update={"atol": 0.1}),
    )["passed"]


def test_expert_row_settings():
    from weightlab.job_worker import parse_options

    assert GenerationPlan(prompt="x").expert_rows is None
    for size in (1, 17, 32, 64, 128, 4096):
        mode = f"fixed_{size}"
        assert GenerationPlan(prompt="x", expert_execution=mode).expert_rows == size
        for plan in (
            GenerationPlan(prompt="x", expert_execution=mode),
            PatchPlan(recipient="x", donor="y", block=0, expert_execution=mode),
            InvariancePlan(prompt="x", neighbor="y", suffix="z", expert_execution=mode),
        ):
            options = parse_options({"kind": plan.operation, **plan.model_dump()})
            assert options["expert_execution"] == mode
    for invalid in (
        "fixed_0",
        "fixed_01",
        "fixed_-1",
        "fixed_1.5",
        "fixed_4097",
        "fixed_",
        32,
        True,
    ):
        with pytest.raises(ValueError):
            GenerationPlan(prompt="x", expert_execution=invalid)


def test_fixed_requires_streamed_qwen4(fixture):
    with pytest.raises(ValueError, match="streamed Qwen4"):
        GenerationPlan(prompt="x", expert_execution="fixed_32").preflight(fixture[0])


def test_plan_errors():
    for fields in (
        {"position": True},
        {"basis": [[], []]},
        {"intervention": "interpolate"},
        {"component": "attention", "stream": 1},
        {"persistent": 1},
        {"strength": 0.6},
    ):
        with pytest.raises(ValueError):
            PatchPlan(recipient="test", donor="ref", block=2, **fields)
    with pytest.raises(ValueError):
        GenerationPlan(prompt="x", interventions=[{"block": 1}])
    with pytest.raises(ValueError):
        PatchPlan(recipient="test", donor="ref", block=0, interventions=[{"block": 2}])


def test_independent_screen(fixture, tmp_path):
    from weightlab.intervention_engine import evaluate

    settings = {"prompts": ["two", "six", "five"], "batch_size": 2, "max_new_tokens": 2}
    base, meta = run(fixture, tmp_path, GenerationPlan(**settings))
    key = meta["baseline_fingerprint"]
    target = {"block": 0, "tensor": "mlp.c_proj.weight", "bounds": [[0, 4], [0, 8]]}
    plan = GenerationPlan(
        **settings,
        expected_baseline_fingerprint=key,
        candidates=[
            {"name": "remove", "weights": [{**target, "operation": "delete"}]},
            {"name": "keep", "weights": [{**target, "operation": "scale", "value": 1}]},
        ],
    )
    events = []
    rows = []
    summary = evaluate(
        fixture[0],
        tmp_path / "job",
        plan.operation,
        plan,
        rows.append,
        progress=events.append,
    )
    assert summary["execution_fingerprint"] == meta["execution_fingerprint"]
    assert summary["intervention_fingerprint"] != meta["intervention_fingerprint"]
    assert summary["candidate_metrics"]["keep"]["changed_rows"] == 0
    assert len(rows) == 3 and any(
        e.get("candidate") == "remove" and e["block"] == 3 and e["token"] == 2
        for e in events
    )
    for original, row in zip(base, rows, strict=True):
        runs = row["runs"]
        assert original["runs"]["baseline"] == runs["baseline"]
        keep = runs["candidate:keep"]
        assert keep["margins"] == runs["baseline"]["margins"]
        edit = runs["candidate:remove"]["edits"][0]
        assert edit["changed"] == 32
        assert edit["before_sha256"] != edit["after_sha256"]
        assert edit["before_sha256"] == keep["edits"][0]["after_sha256"]
    for change in (
        {"prompts": ["six", "two", "five"]},
        {"stop_token_ids": [3]},
        {"batch_size": 1},
    ):
        with pytest.raises(ValueError, match="Incompatible baseline"):
            run(fixture, tmp_path, plan.model_copy(update=change))


def test_stopping_and_activation_hash(fixture, tmp_path):
    fields = {"prompt": "two", "max_new_tokens": 3}
    rows, _ = run(fixture, tmp_path, GenerationPlan(**fields))
    first = rows[0]["runs"]["baseline"]["token_ids"][0]
    rows, _ = run(
        fixture,
        tmp_path,
        GenerationPlan(**fields, stop_token_ids=[first], eos_token_ids=[]),
    )
    stopped = rows[0]["runs"]["baseline"]
    assert stopped["finish_reason"] == "stop" and stopped["text"] == ""
    assert stopped["token_ids"] == [first] and stopped["stop_id"] == first
    (fixture[0].root / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [first]})
    )
    rows, _ = run(fixture, tmp_path, GenerationPlan(**fields))
    assert rows[0]["runs"]["baseline"]["finish_reason"] == "eos"
    rows, _ = run(fixture, tmp_path, GenerationPlan(**fields, min_new_tokens=1))
    assert rows[0]["runs"]["baseline"]["token_ids"][0] != first
    rows, _ = run(
        fixture,
        tmp_path,
        PatchPlan(recipient="two", donor="six", block=0, evaluation="next_token"),
    )
    edit = rows[0]["runs"]["edited"]["edits"][0]
    assert edit["before_sha256"] != edit["after_sha256"] == edit["source_sha256"]


def test_physical_sizes(fixture, tmp_path, monkeypatch):
    from weightlab.intervention_runtime import Decoder

    seen = set()
    forward = Decoder.forward

    def record(self, seqs, *args, **kwargs):
        seen.add((len(seqs), self.width))
        return forward(self, seqs, *args, **kwargs)

    monkeypatch.setattr(Decoder, "forward", record)
    rows, summary = run(
        fixture,
        tmp_path,
        InvariancePlan(
            prompt="two",
            neighbor="six",
            suffix="five",
            batch_sizes=[1, 2, 4],
            atol=1e-5,
        ),
    )
    assert seen == {(1, 2), (2, 2), (4, 2)}
    assert rows[0]["checks"]["batch_size_1_vs_4"]["passed"] and summary["passed"]


def test_stdio_engine(fixture, tmp_path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    root = fixture[0].root
    work = tmp_path / "out"
    params = StdioServerParameters(
        command=sys.executable,
        args=["-B", "-m", "weightlab.server", "--jobs-dir", str(work)],
        env={
            k: os.environ[k]
            for k in (
                "PYTHONPATH",
                "WEIGHTLAB_OPTIONS",
                "HF_HUB_OFFLINE",
                "OMP_NUM_THREADS",
            )
            if k in os.environ
        },
    )

    async def exercise():
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()

            async def call(name, **kw):
                reply = await client.call_tool(name, {"target_path": str(root), **kw})
                assert not reply.isError, reply.content
                return reply.structuredContent

            catalog = (await call("job_catalog"))["experiments"]

            async def execute(name, **plan):
                assert catalog[name]["enabled"]
                job = await call(name, plan=plan)
                assert "job_id" in job, job
                while job["status"] == "running":
                    await asyncio.sleep(0.1)
                    job = await call("job_status", job_id=job["job_id"])
                assert job["status"] == "completed", job
                assert job["output"] is None and not job["result"]["artifacts"]
                return job

            patch = await execute(
                "activation_patch_replay",
                operation="activation_patch_replay",
                recipient="(two) plus one",
                donor="(five) plus six",
                block=0,
                position="closing_parenthesis",
                max_new_tokens=2,
            )
            assert patch["result"]["rows"][0]["identity_equal"]
            generation = await execute(
                "generate_with_interventions",
                prompts=["two", "five"],
                max_new_tokens=3,
                batch_size=2,
                eos_token_ids=[],
                candidates=[
                    {
                        "name": "ablate",
                        "weights": [
                            {
                                "block": 0,
                                "tensor": "mlp.c_proj.weight",
                                "operation": "delete",
                            }
                        ],
                    }
                ],
            )
            assert generation["progress_detail"]["candidate"] == "ablate"
            assert generation["progress_detail"]["token"] == 3
            assert "ablate" in generation["result"]["summary"]["candidate_metrics"]
            assert "candidate:ablate" in generation["result"]["rows"][0]["runs"]
            assert generation["result"]["total"] == 2
            page = await call("job_status", job_id=generation["job_id"], offset=1)
            assert page["result"]["rows"][0]["index"] == 1
            assert page["result"]["next_offset"] is None
            checks = await execute(
                "execution_invariance_test",
                prompt="two",
                neighbor="five",
                suffix="seven",
                atol=1e-6,
            )
            assert checks["result"]["summary"]["passed"]
            assert not work.exists()

    asyncio.run(asyncio.wait_for(exercise(), 240))
