import json
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import save_file

from weightlab.checkpoint import Checkpoint
from weightlab.expert_scan import EMBED, PREFIX
from weightlab.job_worker import main, parse_options


def interventions(kind):
    if kind == "scan":
        return {"kind": kind, "factor": 0.9}
    return {
        "kind": kind,
        "factor": 0.9,
        "expert": 0,
        **({"layers": [0]} if kind == "functional" else {"layer": 0}),
    }


@pytest.mark.parametrize(
    "kind", ["router", "functional", "scan", "contextual", "confirm", "reliability"]
)
def test_explicit_intervention(kind):
    settings = interventions(kind)
    parsed = parse_options(settings)
    assert parse_options(parsed) == parsed
    for key in settings.keys() - {"kind"}:
        if key == "expert" and kind not in {"functional", "router"}:
            continue
        with pytest.raises(ValueError):
            parse_options({k: v for k, v in settings.items() if k != key})


@pytest.mark.parametrize(
    "options",
    [
        None,
        [],
        {},
        {"kind": []},
        {"kind": "other"},
        {"kind": "router", "layer": -1},
        {"kind": "router", "count": True},
        {"kind": "router", "seed": 2**32},
        {"kind": "router", "top_k": 0},
        {"kind": "router", "controls": 33},
        {"kind": "router", "expert": 1024},
        {"kind": "router", "router": "other"},
        {"kind": "router", "factor": False},
        {**interventions("scan"), "count": 257},
        {"kind": "scan", "start": "1"},
        {"kind": "scan", "factor": float("nan")},
        {"kind": "scan", "factor": 1},
        {"kind": "functional", "layers": [0, 0]},
        {"kind": "functional", "layers": [False]},
        {"kind": "functional", "layers": list(range(9))},
        {"kind": "functional", "layers": []},
        {"kind": "functional", "controls": 17},
        {"kind": "functional", "captures": "path"},
        {"kind": "functional", "output": "path"},
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        parse_options(
            {**interventions(options["kind"]), **options}
            if isinstance(options, dict)
            and options.get("kind") in ("router", "scan", "functional")
            else options
        )


@pytest.fixture
def root(tmp_path):
    model = tmp_path / "tiny model"
    model.mkdir()
    config = {
        "num_hidden_layers": 1,
        "num_experts": 4,
        "hidden_size": 3,
        "moe_intermediate_size": 2,
        "num_experts_per_tok": 2,
    }
    (model / "config.json").write_text(json.dumps(config))
    rng = np.random.default_rng(32)
    base = PREFIX.format(0)
    save_file(
        {
            EMBED: rng.normal(size=(10, 3)).astype("f"),
            base + "gate.weight": rng.normal(size=(4, 3)).astype("f"),
            base + "experts.gate_up_proj": rng.normal(size=(4, 4, 3)).astype("f"),
            base + "experts.down_proj": rng.normal(size=(4, 3, 2)).astype("f"),
        },
        str(model / "weights.safetensors"),
    )
    return model


def _result(stdout):
    lines = stdout.splitlines()
    assert len(lines) > 1 and lines[-1].startswith("RESULT ")
    assert stdout.count("RESULT ") == 1 and len(lines[-1].encode()) <= 12000
    assert all(
        name not in stdout
        for name in ("baseline_top_k", "per_input", "logit", "private")
    )
    return json.loads(lines[-1][7:])


def test_router_process(root, tmp_path):
    output = tmp_path / "run"
    options = {**interventions("router"), "count": 4, "start": 1, "controls": 2}
    identity = Checkpoint(root).identity
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "weightlab.job_worker",
            str(root),
            str(output),
            identity,
            json.dumps(options),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    result = _result(run.stdout)
    assert result["artifacts"] == [
        "captures/router.safetensors",
        "records.sqlite",
        "report.json",
    ]
    report = json.loads((output / "report.json").read_text())
    assert report["spec"]["top_k"] == result["summary"]["top_k"] == 2
    assert report["spec"]["tokens"] == [1, 2, 3, 4]
    assert (
        result["summary"]["target"]["changed_sets"] == report["target"]["changed_sets"]
    )
    assert Checkpoint(root).identity == identity


def test_scan(root, tmp_path, capsys):
    main(
        [
            root,
            tmp_path / "scan",
            Checkpoint(root).identity,
            json.dumps({**interventions("scan"), "count": 5}),
        ]
    )
    result = _result(capsys.readouterr().out)
    assert result["summary"]["positions"] == 4
    assert result["artifacts"] == ["experts.csv", "layers.csv", "report.json"]


@pytest.mark.parametrize("supplied", [False, True])
def test_functional(root, tmp_path, capsys, supplied):
    options = {
        **interventions("functional"),
        "layers": [0],
        "count": 4,
        "controls": 2,
        "expert": 1,
    }
    if not supplied:
        options["start"] = 0
    output = tmp_path / "results"
    args = [root, output, Checkpoint(root).identity, json.dumps(options)]
    if supplied:
        source = tmp_path / "private"
        source.mkdir()
        save_file(
            {"router_input.0": np.ones((4, 3), dtype="f")},
            str(source / "inputs.safetensors"),
        )
        args.append(source)
    main(args)
    summary = _result(capsys.readouterr().out)["summary"]
    assert summary["input_kind"] == (
        "supplied router inputs" if supplied else "raw embedding rows"
    )
    report = json.loads((output / "report.json").read_text())
    assert (
        summary["layers"][0]["target"]["relative_shift"]
        == report["layers"][0]["target"]["relative_shift"]
    )


def test_rejections(root, tmp_path):
    output = tmp_path / "out"
    options = json.dumps({**interventions("scan"), "count": 2})
    identity = Checkpoint(root).identity
    for args in (
        [root, output, "wrong", options],
        [root, root / "out", identity, options],
        [root, tmp_path, identity, options],
        [root, output, identity, options, tmp_path],
        [root, output, identity, '{"kind":"scan","command":"x"}'],
    ):
        with pytest.raises(ValueError):
            main(args)
    assert not output.exists() and not (root / "out").exists()


def test_contextual_summary(root, tmp_path, monkeypatch, capsys):
    def evaluate(model, output, kind, **kwargs):
        assert kind == "contextual"
        assert model == root
        output.mkdir()
        report = {
            "questions": ["private"],
            "scores": {"target": {"correct": 1, "logits": [1]}},
            "edits": {
                "target": {"before": 1, "after": 0, "set_changes": 1, "last_changes": 0}
            },
        }
        (output / "report.json").write_text(json.dumps(report))

    monkeypatch.setattr("weightlab.adapters.evaluate_study", evaluate)
    main(
        [
            root,
            tmp_path / "out",
            Checkpoint(root).identity,
            json.dumps(interventions("contextual")),
        ]
    )
    assert _result(capsys.readouterr().out)["summary"]["correct"] == {"target": 1}


def test_functional_auto_window(root, tmp_path, capsys):
    from safetensors.numpy import load_file

    from weightlab.functional import replay

    weights = root / "weights.safetensors"
    arrays = load_file(weights)
    arrays[EMBED] = np.tile(arrays[EMBED], (52, 1))
    save_file(arrays, weights)
    options = parse_options(interventions("functional"))
    main([root, tmp_path / "job", Checkpoint(root).identity, json.dumps(options)])
    summary = _result(capsys.readouterr().out)["summary"]
    actual = json.loads((tmp_path / "job/report.json").read_text())
    direct = replay(root, tmp_path / "direct", layers=[0], expert=0, factor=0.9)
    assert actual == direct
    assert summary["start"] == 512 and summary["count"] == 8
    assert actual["layers"][0]["target"]["expert"] == 0
    assert len(actual["layers"][0]["controls"]) == 3


def test_functional_auto_capture_window(root, tmp_path, capsys):
    source = tmp_path / "captures"
    source.mkdir()
    save_file(
        {"router_input.0": np.ones((7, 3), dtype="f")},
        str(source / "inputs.safetensors"),
    )
    main(
        [
            root,
            tmp_path / "job",
            Checkpoint(root).identity,
            json.dumps(interventions("functional")),
            source,
        ]
    )
    summary = _result(capsys.readouterr().out)["summary"]
    assert summary["start"] == 0 and summary["count"] == 7
    assert [row["layer"] for row in summary["layers"]] == [0]


@pytest.mark.parametrize("kind", ["functional", "router"])
def test_expert_limit(kind):
    assert parse_options({**interventions(kind), "expert": 1023})["expert"] == 1023
    with pytest.raises(ValueError):
        parse_options({**interventions(kind), "expert": 1024})


def test_catalog_resolves_top_k(root, tmp_path):
    from weightlab.jobs import Jobs

    cp = Checkpoint(root)
    manager = Jobs(tmp_path / "jobs")
    assert manager.catalog(cp)["experiments"]["router"]["defaults"]["top_k"] == 2


def test_worker_inherits_openblas(monkeypatch, root, tmp_path):
    from weightlab.jobs import _worker

    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "3")
    monkeypatch.setattr(subprocess, "Popen", lambda _, **kw: kw["env"])
    assert (
        _worker(Checkpoint(root), tmp_path / "job", {}, None)["OPENBLAS_NUM_THREADS"]
        == "3"
    )


def test_job_requirements(root, tmp_path):
    from weightlab.jobs import Jobs

    cp = Checkpoint(root)
    manager = Jobs(tmp_path / "jobs")
    info = manager.start(cp, "router")
    assert info["supported"] is False and set(info["missing_requirements"]) == {
        "layer",
        "expert",
        "factor",
    }
    info = manager.start(cp, "contextual", {"layer": 0, "factor": 0.5})
    assert (
        not info["supported"]
        and info["unsupported_reason"]
        and info["missing_requirements"]
    )
    assert not manager.records and not manager.directory.exists()


def test_missing_fanout_requires_explicit_top_k(root, tmp_path):
    from weightlab.jobs import Jobs

    (root / "config.json").unlink()
    cp = Checkpoint(root / "weights.safetensors")
    manager = Jobs(tmp_path / "jobs")
    experiments = manager.catalog(cp)["experiments"]
    for kind in ("router", "scan", "functional"):
        assert experiments[kind]["supported"]
        assert "top_k" not in experiments[kind]["defaults"]
        assert "top_k" in experiments[kind]["required"]
        opts = interventions(kind)
        opts.pop("kind")
        assert manager.start(cp, kind, opts)["missing_requirements"] == ["top_k"]
    for kind in ("contextual", "confirm", "reliability", "block_replay"):
        info = experiments[kind]
        assert (
            not info["supported"]
            and info["unsupported_reason"]
            and info["missing_requirements"]
        )
    assert not manager.records
