import io
import threading
from types import SimpleNamespace

import pytest

from weightlab import jobs


@pytest.fixture
def cp(tmp_path, monkeypatch):
    monkeypatch.setattr(
        jobs.Jobs,
        "_capability",
        lambda self, cp, kind: {
            "routed_layers": [0],
            "supported": True,
            "required": ["layer", "factor", "expert"],
        },
    )
    return SimpleNamespace(
        path=tmp_path / "model", root=tmp_path / "model", identity="abc"
    )


def test_protected_paths(cp, tmp_path):
    for base in (cp.root, tmp_path / "ref", tmp_path / "capture"):
        with pytest.raises(ValueError, match="outside"):
            jobs.Jobs(base / "out").start(
                cp, "router", protected=[tmp_path / "ref", tmp_path / "capture"]
            )
        assert not base.exists()


class Fake:
    def __init__(self):
        self.stdout = io.StringIO("layer 1/40\n")
        self.exit = threading.Event()
        self.returncode = None

    def wait(self, timeout=5):
        assert self.exit.wait(timeout)
        return self.returncode

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 1
        self.exit.set()


def test_shutdown(monkeypatch, cp, tmp_path):
    p = Fake()
    monkeypatch.setattr(jobs, "_worker", lambda *_: p)
    j = jobs.Jobs(tmp_path / "jobs")
    assert not j.start(cp, "confirm")["supported"]
    with pytest.raises(ValueError):
        j.start(cp, "router", {"kind": "contextual"})
    with pytest.raises(ValueError):
        j.start(cp, "router", capture_job_id="../anything")
    uid = j.start(cp, "router", {"layer": 0, "expert": 0, "factor": 0.9})["job_id"]
    with pytest.raises(ValueError, match="already running"):
        j.start(cp, "router", {"layer": 0, "expert": 0, "factor": 0.9})
    j.close()
    assert p.exit.is_set() and j.active is None
    assert j.status(uid)["status"] == "cancelled"
    assert j.cancel(uid) == j.status(uid)
    with pytest.raises(ValueError, match="closed"):
        j.start(cp, "router", {"layer": 0, "expert": 0, "factor": 0.9})


@pytest.mark.parametrize(
    "line,code,ok",
    [
        ('RESULT {"kind":"router","artifacts": []}', 0, True),
        ('RESULT {"kind":"router","artifacts": []}', 1, False),
        ("RESULT not-json", 0, False),
        ("no summary", 0, False),
    ],
)
def test_result_integrity(monkeypatch, tmp_path, cp, line, code, ok):
    p = Fake()
    p.stdout = io.StringIO(line + "\n")
    monkeypatch.setattr(jobs, "_worker", lambda *_: p)
    j = jobs.Jobs(tmp_path / "jobs")
    uid = j.start(cp, "router", {"layer": 0, "expert": 0, "factor": 0.9})["job_id"]
    with j.lock:
        active = j.active
        p.returncode = code
        p.exit.set()
    if active:
        active[2].join(3)
    record = j.status(uid)
    assert record["status"] == ("completed" if ok else "failed")
    assert ("result" in record) == ok
    assert "result" not in j.listing()["jobs"][0]
