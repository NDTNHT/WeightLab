import json
import re
import sqlite3
from pathlib import Path

import pytest

from weightlab.checkpoint import Checkpoint
from weightlab.demo import create
from weightlab.experiments import Lab
from weightlab.manifests import Grade, Manifest, export, record
from weightlab.manifests import create as save

PLAN = {
    "model_revision": "m1",
    "tokenizer_revision": "t1",
    "dataset": "small",
    "dataset_revision": "d1",
    "split": "test",
    "item_ids": ["z", "a"],
    "seed": 7,
    "precision": "bf16",
    "grading_rule": "exact",
    "intervention": "disable expert 1",
    "trials": 2,
}
GRADES = {
    "a": Grade(baseline=True, edited=True),
    "z": Grade(baseline=False, edited=True),
}


@pytest.fixture
def lab(tmp_path):
    create(tmp_path / "base")
    return Lab(Checkpoint(tmp_path / "base"), tmp_path / "db.sqlite")


def test_guide_roundtrip_and_read_only_export(lab, monkeypatch):
    doc = (
        Path(__file__).resolve().parents[1]
        / "skills/neural-weight-analysis/references/manifests.md"
    )
    blocks = re.findall(
        r"```json\s+(.*?)```", doc.read_text(encoding="utf-8"), re.DOTALL
    )
    plan, submission, query = map(json.loads, blocks)
    key = save(lab, Manifest(**plan["manifest"]))["manifest_id"]
    grades = {k: Grade(**value) for k, value in submission["grades"].items()}
    oid = record(lab, key, grades)["outcome_id"]
    assert oid in {row["id"] for row in lab.search(key, 10)}
    monkeypatch.setattr(lab, "save", lambda *args: pytest.fail("export wrote a record"))
    ids = {"<manifest_id>": key, "<outcome_id>": oid}
    bundle = export(lab, **{k: ids[v] for k, v in query.items()})
    assert bundle["schema_version"] == "weightlab.report.v1"
    assert bundle["outcomes"]["summary"]["repaired"] == 1
    assert bundle["patch_recipe"] is None


def test_checkpoint_scope_and_multiple_results(lab, monkeypatch):
    key = save(lab, Manifest(**PLAN))["manifest_id"]
    a = record(lab, key, GRADES)["outcome_id"]
    b = record(lab, key, GRADES | {"z": Grade(baseline=False, edited=False)})[
        "outcome_id"
    ]
    assert a != b
    assert export(lab, key, a)["outcomes"]["summary"]["repaired"] == 1
    assert export(lab, key, b)["outcomes"]["summary"]["repaired"] == 0
    monkeypatch.setattr(lab, "identity", "unrelated")
    with pytest.raises(ValueError, match="unknown record"):
        export(lab, key, a)


def test_linkage(lab):
    plan = Manifest(**PLAN)
    key = save(lab, plan)["manifest_id"]
    assert save(lab, plan)["manifest_id"] == key
    assert export(lab, key)["outcomes"] is None
    res = record(lab, key, GRADES)
    assert res == record(lab, key, dict(reversed(list(GRADES.items()))))
    oid = res["outcome_id"]
    other = save(lab, Manifest(**(PLAN | {"seed": 8})))["manifest_id"]
    with pytest.raises(ValueError, match="different manifest"):
        export(lab, other, oid)
    with pytest.raises(ValueError, match="Expected manifest"):
        record(lab, oid, GRADES)
    with pytest.raises(ValueError, match="export_experiment"):
        lab.compare_records([oid, key])
    data = json.loads(json.dumps(export(lab, key, oid), allow_nan=False))
    assert data["manifest"] == plan.model_dump()
    assert data["outcomes"]["grades"]["z"] == {"baseline": False, "edited": True}
    assert res["summary"]["repaired"] == 1 and res["summary"]["trials"] == 2
    with sqlite3.connect(lab.db) as db:
        db.execute("UPDATE records SET body='{}' WHERE id=?", (oid,))
    with pytest.raises(ValueError, match="integrity"):
        export(lab, key, oid)


@pytest.mark.parametrize(
    "change",
    [
        {"item_ids": ["a", "a"]},
        {"seed": True},
        {"item_ids": []},
        {"intervention": None},
        {"patch": "a" * 64},
        {"split": "bad"},
        {"dataset_revision": " "},
        {"schema_version": "v2"},
    ],
)
def test_invalid(lab, change):
    with pytest.raises(ValueError):
        save(lab, Manifest(**(PLAN | change)))
    assert not lab.db.exists()


def test_full_digest_is_opt_in_and_rechecked(lab, monkeypatch):
    cp = lab.models["base"]
    sha = cp.content_digest()["content_sha256"]
    key = save(lab, Manifest(**PLAN, checkpoint_sha256=sha))["manifest_id"]
    assert export(lab, key)["manifest"]["checkpoint_sha256"] == sha
    monkeypatch.setattr(cp, "content_digest", lambda: {"content_sha256": "0" * 64})
    for fn in (
        lambda: save(lab, Manifest(**PLAN, checkpoint_sha256=sha)),
        lambda: export(lab, key),
        lambda: record(lab, key, GRADES),
    ):
        with pytest.raises(ValueError, match="digest mismatch"):
            fn()
    assert len(lab.search("", 10)) == 1
    save(lab, Manifest(**PLAN))


def test_reject_bad_grades(lab):
    key = save(lab, Manifest(**PLAN))["manifest_id"]
    for ids in (["a"], ["z", "a", "q"], ["a", "q"]):
        with pytest.raises(ValueError, match="exactly"):
            record(lab, key, {i: GRADES["a"] for i in ids})
    with pytest.raises(ValueError):
        Grade(baseline=1, edited=True)
    assert len(lab.search("", 10)) == 1
