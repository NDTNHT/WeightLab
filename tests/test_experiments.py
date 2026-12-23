import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from weightlab.experiments import Edit, Lab, Limits, Matrix, transform


def _lab(tmp_path):
    model = SimpleNamespace(
        identity="base",
        read=lambda name, **kwargs: np.eye(3, dtype=np.float32),
    )
    return Lab(model, tmp_path / "new db #1" / "db.sqlite")


def test_inspection_no_db(tmp_path):
    lab = _lab(tmp_path)
    assert lab.search("", 10) == []
    with pytest.raises(ValueError, match="unknown record"):
        lab.record("a" * 64)
    preview = lab.propose(
        Matrix(name="a"), Edit(operation="scale", factor=0.99), "test", Limits(), False
    )
    assert preview["patch"] is None
    assert not lab.db.parent.exists()


def test_records_scoped_verified_and_bounded(tmp_path):
    lab = _lab(tmp_path)

    def save(score, dataset="dev"):
        return lab.save(
            "numerical",
            {
                "dataset": dataset,
                "settings": "v1",
                "question": "Q",
                "results": {
                    "selector": {"name": "a"},
                    "method": "m",
                    "representation": "decoded",
                    "metrics": {"score": score, "flag": True, "array": [3]},
                },
            },
        )

    ids = [save(1), save(3), save(8, "test"), save(10, None)]
    assert len(lab.search("Q", 10)) == 4
    original = lab.db.read_bytes()
    report = lab.compare_records(ids)
    json.dumps(report, allow_nan=False)
    _, second, third, last = report["records"]
    assert second["delta_from_first"] == {"score": 2}
    assert not third["comparable"] and "delta_from_first" not in third
    assert not last["comparable"] and "different dataset" in last["limitations"]
    assert lab.db.read_bytes() == original
    for bad in (ids[:1], ids * 3, [ids[0]] * 2):
        with pytest.raises(ValueError, match="distinct"):
            lab.compare_records(bad)
    other = Lab(SimpleNamespace(identity="other"), lab.db)
    with pytest.raises(ValueError, match="unknown"):
        other.compare_records(ids)
    with closing(sqlite3.connect(lab.db)) as conn, conn:
        conn.execute("UPDATE records SET body='{}' WHERE id=?", (ids[0],))
    with pytest.raises(ValueError, match="integrity"):
        lab.compare_records(ids)


def test_patch_comparison(tmp_path):
    lab = _lab(tmp_path)

    def propose(name, factor):
        return lab.propose(
            Matrix(name=name),
            Edit(operation="scale", factor=factor),
            "test",
            Limits(),
            True,
        )["patch"]

    ids = [propose("a", 0.98), propose("a", 0.96), propose("b", 0.99)]
    _, second, third = lab.compare_records(ids)["records"]
    assert second["delta_from_first"]["relative_norm"] == pytest.approx(0.02, abs=1e-6)
    assert not third["comparable"]
    assert lab.read(Matrix(name="a", patch=ids[0]))[0, 0] == np.float32(0.98)


def test_fp64_cannot_silently_round_unedited_values():
    a = np.diag([1.0, 1.0 + 2**-40])
    edit = Edit(operation="row", index=0, factor=0.99)
    with pytest.raises(ValueError, match="F64"):
        transform(a, edit, Limits())
    assert transform(np.eye(2), edit, Limits())[0].dtype == np.float32


def test_existing_empty_db_and_dataset_free_comparison(tmp_path):
    lab = _lab(tmp_path)
    lab.db.parent.mkdir()
    lab.db.touch()
    assert lab.search("", 5) == []
    with pytest.raises(ValueError, match="unknown"):
        lab.record("a" * 64)
    assert lab.db.stat().st_size == 0

    def save(kind, score):
        return lab.save(
            kind,
            {
                "question": "q",
                "settings": "v1",
                "results": {
                    "method": "test",
                    "selector": {"name": "x"},
                    "representation": "decoded",
                    "metrics": {str(i): score for i in range(50)},
                },
            },
        )

    for kind in ("numerical", "behavioral"):
        entries = lab.compare_records([save(kind, 1), save(kind, 2)])["records"]
        item = entries[1]
        assert len(item["metrics"]) == 24 and item["omitted_metrics"] == 26
        if kind == "numerical":
            assert len(item["delta_from_first"]) == 24
            assert item["omitted_deltas"] == 26
        else:
            assert not item["comparable"] and item["missing_context"] == ["dataset"]
