"""Live progress frames must not be retained or counted as answers."""

import io
import json
import sys
from types import SimpleNamespace

import pytest

from weightlab import job_worker, jobs

EVENT = {
    "mode": "edited",
    "offset": 3,
    "batch_size": 2,
    "token": 1,
    "tokens": 2,
    "block": 1,
    "blocks": 4,
}
KIND = "generate_with_interventions"


def test_live_progress(tmp_path, monkeypatch, capsys):
    def evaluate(cp, output, kind, plan, emit, *, progress):
        for token in (1, 2):
            for block in range(1, 5):
                progress(dict(EVENT, token=token, block=block, candidate="test-1"))
        emit({"index": 3})
        return {}

    monkeypatch.setitem(
        sys.modules, "weightlab.intervention_engine", SimpleNamespace(evaluate=evaluate)
    )
    monkeypatch.setattr(jobs.PLANS[KIND], "preflight", lambda self, cp: None)
    ticks = iter([0, 0.01, 1, 1.01, 2, 2.01, 2.02, 2.03])
    monkeypatch.setattr(
        job_worker, "time", SimpleNamespace(monotonic=lambda: next(ticks))
    )
    summary, count = job_worker._intervene(
        None, tmp_path, {"kind": KIND, "prompt": "secret"}
    )
    frames = capsys.readouterr().out
    assert "secret" not in frames
    assert count == 1
    frames += (
        "RESULT "
        + json.dumps(
            {"kind": KIND, "total": count, "summary": summary, "artifacts": []}
        )
        + "\n"
    )
    manager = jobs.Jobs(tmp_path)
    record = manager.records["id"] = {"job_id": "id", "kind": KIND, "status": "running"}
    observations = []

    class Pipe(io.StringIO):
        def readline(self, bound):
            observations.append(manager.status("id"))
            return super().readline(bound)

    worker = SimpleNamespace(
        stdin=io.StringIO(), stdout=Pipe(frames), wait=lambda: 0, returncode=0
    )
    manager._watch(worker, record, "{}")
    assert observations[1]["progress"] == "test-1 edited at row 4, token 1/2, block 1/4"
    live = [
        o["progress_detail"]
        for o in observations
        if o.get("progress", "").startswith("test-1")
    ]
    assert [(event["token"], event["block"]) for event in live] == [
        (1, 1),
        (1, 3),
        (1, 4),
        (2, 1),
        (2, 4),
    ]
    final = manager.status("id")
    assert final["progress"] == "Completed"
    assert final["progress_detail"] == dict(EVENT, token=2, block=4, candidate="test-1")
    assert final["result"]["rows"] == [{"index": 3}]


@pytest.mark.parametrize(
    "change",
    [
        {"prompt": "secret"},
        {"mode": "secret\nROW {}"},
        {"block": 5},
        {"tokens": 0},
        {"token": True},
        {"batch_size": -1},
        {"candidate": "secret" * 100},
    ],
)
def test_invalid_progress_is_private(change, tmp_path):
    manager = jobs.Jobs(tmp_path)
    record = manager.records["id"] = {"job_id": "id", "kind": KIND, "status": "running"}
    worker = SimpleNamespace(
        stdin=io.StringIO(),
        stdout=io.StringIO("PROGRESS " + json.dumps(EVENT | change)),
        poll=lambda: 1,
        returncode=1,
    )
    manager._watch(worker, record, "{}")
    assert record["status"] == "failed"
    assert "secret" not in str(record)
    assert "progress_detail" not in record
