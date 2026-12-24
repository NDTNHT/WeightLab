import asyncio
import io
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from safetensors.numpy import save_file

from weightlab.checkpoint import Checkpoint
from weightlab.demo import create
from weightlab.experiments import Edit, Lab, Limits, Matrix, transform
from weightlab.server import build

PREFIX = "model.layers.0.mlp.experts."
GATE = {"name": PREFIX + "gate_proj.weight", "expert": 0}


@pytest.mark.parametrize("transport", ["stdio", "inprocess"])
def test_tool_suite(tmp_path, transport):
    root = tmp_path / "demo"
    create(root)
    captured = tmp_path / "captures"
    captured.mkdir()
    save_file(
        {
            "prompt": np.ones((2, 4), dtype=np.float32),
            "trace.clean": np.array([[[3.0, 1.0]], [[3.0, 1.0]]]),
            "trace.variant": np.array([[[1.0, 3.0]], [[3.0, 1.0]]]),
            "trace.head": np.eye(2),
        },
        str(captured / "tokens.safetensors"),
    )
    db = tmp_path / "records.sqlite"
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            *(["-I"] if sys.flags.isolated else []),
            "-m",
            "weightlab.server",
            "--db",
            str(db),
        ],
    )
    original = (root / "model.safetensors").read_bytes()

    async def exercise(names, call):
        async def invoke(name, /, **kwargs):
            kwargs.update(target_path=str(root))
            if name not in optional - {
                "capture_layerwise_semantic_margin",
                "capture_representation_invariance",
                "save_manifest",
                "save_outcomes",
                "export_experiment",
            } and name not in {
                "activation_summary",
                "activation_contrast",
                "routing_summary",
            }:
                kwargs.update(reference_path=str(root), captures_path=str(captured))
            result = await call(name, kwargs)
            assert result.get("supported") is not False, (name, result)
            json.dumps(result, allow_nan=False)
            names.discard(name)
            return result

        guides = (
            Path(__file__).resolve().parents[1]
            / "skills/neural-weight-analysis/references"
        )
        examples = {}
        for guide in ("decisions", "semantic", "tracing", "controls", "causal"):
            text = (guides / f"{guide}.md").read_text(encoding="utf-8")
            for block in re.findall(r"```json\s+(.*?)```", text, re.DOTALL):
                examples.update(json.loads(block))
        assert len(examples) == 8
        optional = {
            *examples,
            "capture_representation_invariance",
            "capture_layerwise_semantic_margin",
            "save_manifest",
            "save_outcomes",
            "export_experiment",
            "behavioral_contrast",
            "expert_interaction",
            "rank_candidates",
            "paired_evaluation",
        }
        assert len(names) == 50
        assert names >= optional

        assert (await invoke("checkpoint_summary"))["tensors"] == 4
        assert len((await invoke("checkpoint_digest"))["content_sha256"]) == 64
        await invoke(
            "tensor_statistics", name=GATE["name"], bins=8, percentiles=[5, 95]
        )
        assert (await invoke("compare_layers"))["status_counts"] == {"compared": 4}
        block = await invoke("quantization_error", **GATE, block_size=[2, 2])
        assert block["global"]["rmse"] == 0
        approx = await invoke("randomized_spectrum", **GATE, k=2)
        assert approx["approximate"]
        assert (await invoke("tensor_inventory", query="experts"))["total"] == 3
        region = {"name": GATE["name"], "bounds": [[0, 2], [0, 3], [1, 4]]}
        report = await invoke("inspect_region", region=region, offset=2, count=1)
        assert report["preview"][0]["coordinates"] == [0, 0, 3]
        assert report["next_offset"] == 3
        diff = await invoke(
            "compare_tensor_storage",
            left=region,
            right=dict(region, source="reference"),
        )
        assert diff["changed_elements"] == 0
        assert (
            len((await invoke("tensor_preview", matrix=GATE, raw=True))["hex_bytes"])
            == 128
        )
        assert (await invoke("matrix_stats", matrix=GATE))["elements"] == 24
        await invoke("matrix_spectrum", matrix=GATE, k=2)
        proposal = {
            "matrix": GATE,
            "edit": {"operation": "row", "factor": 0.98, "index": 1},
            "hypothesis": "sensitivity",
        }
        assert (await invoke("propose_patch", **proposal))["patch"] is None
        for precision in ("fp8", "int8", "fp16", "bf16", "fp32"):
            trial = await invoke("propose_patch", **proposal, precision=precision)
            assert trial["report"]["precision"] == (
                "fp8_e4m3" if precision == "fp8" else precision
            )
        assert not db.exists()
        patch = (await invoke("propose_patch", persist=True, **proposal))["patch"]
        assert (await invoke("verify_patch", patch=patch))["original_matches"]
        candidate = dict(GATE, patch=patch)
        assert (
            await invoke(
                "compare_matrices",
                reference=GATE,
                candidate=candidate,
                inputs={"name": "prompt"},
            )
        )["outputs"]["rmse"] > 0
        await invoke(
            "expert_replay",
            gate=candidate,
            up=dict(GATE, name=PREFIX + "up_proj.weight"),
            down=dict(GATE, name=PREFIX + "down_proj.weight"),
            inputs={"name": "prompt"},
            neuron=1,
            factor=0,
        )
        await invoke(
            "analyze_capture", analysis="activation", observed={"name": "prompt"}
        )
        await invoke("activation_summary", activations=[[1, 0]])
        await invoke("activation_contrast", observed=[[1], [2]], reference=[[0], [0]])
        await invoke("routing_summary", probabilities=[[0.8, 0.2]], k=1)
        manifest = await invoke(
            "save_manifest",
            manifest={
                "patch": patch,
                "model_revision": "v1",
                "tokenizer_revision": "t1",
                "dataset": "math",
                "dataset_revision": "v2",
                "split": "test",
                "seed": 10,
                "precision": "fp32",
                "grading_rule": "exact",
                "item_ids": ["q1"],
            },
        )
        saved = await invoke(
            "save_outcomes",
            manifest_id=manifest["manifest_id"],
            grades={"q1": {"baseline": False, "edited": True}},
        )
        bundle = await invoke(
            "export_experiment",
            manifest_id=manifest["manifest_id"],
            outcome_id=saved["outcome_id"],
        )
        assert bundle["patch_recipe"]["target"]["name"] == GATE["name"]
        assert bundle["outcomes"]["summary"]["repaired"] == 1
        traces = {
            "blocks": [4, 9],
            "item_ids": ["q"],
            "clean": "trace.clean",
            "variant": "trace.variant",
        }
        shift = await invoke(
            "capture_representation_invariance",
            **traces,
            clean_margins=[1],
            variant_margins=[-1],
            transformation="rotation",
        )
        assert shift["mean_final_margin_delta"] == -2
        margin = await invoke(
            "capture_layerwise_semantic_margin",
            **traces,
            head="trace.head",
            correct=["red"],
            clean_order=[["red", "blue"]],
            variant_order=[["blue", "red"]],
            normalization="rmsnorm",
        )
        assert margin["layers"][1]["lost_lead"] == 1
        assert shift["capture_checkpoint"] == margin["capture_checkpoint"]
        for name, arguments in examples.items():
            report = await invoke(name, **arguments)
            assert report
            if name == "counterfactual_patch":
                assert report["net_restoration_rate"] == 1
                assert report["identity_decision_flips"] == 0
            if name == "expert_causal_contribution":
                (pair,) = report["matched_conditions"]
                assert (
                    pair["effects"]["baseline_minus_weakened"]["helpful_to_harmful"]
                    == 1
                )
            if name == "semantic_answer_consistency":
                guide = (guides / "semantic.md").read_text(encoding="utf-8")
                (example,) = re.findall(r"```jsonc\s+(.*?)```", guide, re.DOTALL)
                graded = await invoke(name, items=[json.loads(example)])
                assert graded["mean_item_accuracy"] == 1
                assert graded["mean_pair_agreement"] == 0
            if name == "random_control_distribution":
                compared = await invoke(
                    name,
                    **arguments,
                    experiment_id=report["experiment_id"],
                    target_outcome=1,
                    control_outcomes={c["id"]: 0 for c in report["controls"]},
                )
                assert compared["comparison"]["empirical_upper_tail"] == 0
                assert compared["comparison"]["empirical_lower_tail"] == 1
        await invoke("behavioral_contrast", success=[[1], [2]], failure=[[0], [0]])
        x, y = [True, False], [True, True]
        scores = await invoke(
            "paired_evaluation", baseline=x, edited=y, split="development"
        )
        assert scores["repaired"] == 1
        await invoke(
            "expert_interaction",
            baseline=x,
            a=x,
            b=y,
            both=y,
            split="development",
        )
        await invoke(
            "rank_candidates",
            baseline=x,
            candidates={"a": y},
            domains=["math", "logic"],
            split="development",
        )
        record = await invoke(
            "save_evidence",
            level="storage",
            question="demo",
            results=report,
        )
        assert len((await invoke("search_evidence", query="demo"))["records"]) == 1
        await invoke("read_record", record_id=record["id"])
        comparison = await invoke("compare_records", record_ids=[patch, record["id"]])
        assert not comparison["records"][1]["comparable"]
        assert names == {
            "job_status",
            "job_start",
            "job_catalog",
            "job_cancel",
            "job_list",
            "block_replay",
            "activation_patch_replay",
            "generate_with_interventions",
            "execution_invariance_test",
        }
        return patch

    async def run_stdio():
        async with (
            stdio_client(params) as (reader, writer),
            ClientSession(reader, writer) as client,
        ):
            await client.initialize()
            names = {tool.name for tool in (await client.list_tools()).tools}

            async def call(name, kwargs):
                result = await client.call_tool(name, kwargs)
                assert not result.isError, result.content
                return result.structuredContent

            return await exercise(names, call)

    async def run_local():
        server = build(db=db)
        tools = await server.list_tools()
        assert {t.name for t in tools if not t.annotations.readOnlyHint} == {
            "propose_patch",
            "save_evidence",
            "save_manifest",
            "save_outcomes",
            "job_start",
            "job_cancel",
            "block_replay",
            "activation_patch_replay",
            "generate_with_interventions",
            "execution_invariance_test",
        }

        async def call(name, kwargs):
            _, result = await server.call_tool(name, kwargs)
            return result

        return await exercise({t.name for t in tools}, call)

    if transport == "stdio":
        patch = asyncio.run(asyncio.wait_for(run_stdio(), 40))
    else:
        with pytest.raises(StopIteration) as finished:
            run_local().send(None)
        patch = finished.value.value
    lab = Lab(Checkpoint(root), db)
    assert lab.read(Matrix(**GATE, patch=patch)).shape == (6, 4)
    with pytest.raises(ValueError, match="exact"):
        lab.read(Matrix(**dict(GATE, expert=1), patch=patch))
    assert (root / "model.safetensors").read_bytes() == original


@pytest.mark.parametrize(
    "args",
    [
        {"operation": "scale"},
        {"operation": "row", "index": 0},
        {"operation": "column", "index": 1},
        {"operation": "weight", "index": 0, "column": 0},
        {"operation": "singular", "index": 0},
        {"operation": "rank_one", "left": [1, 0], "right": [0, 1]},
    ],
)
def test_budget(args):
    a = np.diag([2.0, 1.0])
    edit = Edit(**args, factor=0.01 if args["operation"] == "rank_one" else 0.99)
    b, r = transform(a, edit, Limits())
    assert r["changed"] and not np.array_equal(a, b)
    with pytest.raises(ValueError, match="exceeds"):
        transform(a, edit, Limits(changed=0))
    np.testing.assert_array_equal(a, np.diag([2.0, 1.0]))


def test_switch_targets(tmp_path):
    first = tmp_path / "first"
    create(first)
    other = tmp_path / "single.safetensors"
    save_file({"x": np.eye(2)}, other)
    server = build(db=tmp_path / "db", jobs_dir=tmp_path / "jobs")

    async def check():
        async def call(name, **args):
            return (await server.call_tool(name, args))[1]

        async def summary(path):
            return await call("checkpoint_summary", target_path=str(path))

        assert (await summary(first))["tensors"] == 4
        assert (await summary(other))["tensors"] == 1
        assert (await summary(first))["tensors"] == 4
        for name, args in (
            ("job_start", {"kind": "router", "target_path": str(other)}),
            ("job_catalog", {}),
            ("block_replay", {"target_path": str(other), "plan": {}}),
        ):
            report = await call(name, **args)
            assert (
                report["supported"] is False
                and report["missing_requirements"]
                and report["unsupported_reason"]
            )
        assert not (tmp_path / "jobs").exists()
        assert not (tmp_path / "db").exists()

    asyncio.run(check())


@pytest.mark.parametrize("exit_code,total", [(0, 2), (1, 2), (0, 3)])
def test_intervention_transport(tmp_path, monkeypatch, exit_code, total):
    from weightlab import jobs

    kind = "generate_with_interventions"
    prompt = "私の質問" * 5000
    answer = "đáp án" * 4000
    rows = [{"answer": answer}, {"answer": "second"}]
    stdout = "".join("ROW " + json.dumps(row) + "\n" for row in rows)
    stdout += (
        "RESULT " + json.dumps({"kind": kind, "total": total, "artifacts": []}) + "\n"
    )
    received = []

    class Input(io.StringIO):
        def close(self):
            if not self.closed:
                received.append(json.loads(self.getvalue()))
            super().close()

    def launch(args, **opts):
        assert args[-1] == "-" and opts["stdin"] == subprocess.PIPE
        return SimpleNamespace(
            stdin=Input(),
            stdout=io.StringIO(stdout),
            wait=lambda: exit_code,
            returncode=exit_code,
            poll=lambda: exit_code,
        )

    cp = SimpleNamespace(path=tmp_path / "model", identity="test")
    manager = jobs.Jobs(tmp_path / "private")
    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(
        manager, "_capability", lambda *args: {"supported": True, "required": []}
    )
    monkeypatch.setattr(jobs.PLANS[kind], "preflight", lambda self, cp: None)
    started = manager.start(cp, kind, {"prompt": prompt})
    uid = started["job_id"]
    assert started["output"] is None and "prompt" not in started["options"]
    with manager.lock:
        active = manager.active
    if active:
        active[2].join(timeout=10)
    assert received[0]["prompt"] == prompt
    record = manager.status(uid)
    assert not manager.directory.exists()
    assert "result" not in manager.listing()["jobs"][0]
    if exit_code or total != len(rows):
        assert record["status"] == "failed"
        assert "result" not in record and not manager.answers
        return
    assert record["result"]["rows"] == rows[:1]
    assert record["result"]["next_offset"] == 1
    assert manager.status(uid, offset=1)["result"]["next_offset"] is None
    assert manager.status(uid, limit=2)["result"]["rows"] == rows
    with pytest.raises(ValueError):
        manager.status(uid, offset=-1)
    manager._evict_oldest()
    assert not manager.answers and manager.retained_bytes == 0
