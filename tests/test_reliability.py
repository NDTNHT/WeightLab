import numpy as np
import pytest

from weightlab.reliability import (
    N,
    items,
    metrics,
    probabilities,
    prompt,
    rotations,
    summarize,
)


def test_design():
    rows = items()
    assert len(rows) == N and rows == items()
    assert {r["family"] for r in rows[:32]}.isdisjoint({r["family"] for r in rows[32:]})
    for r in rows:
        assert len(set(r["options"])) == 4
        assert "A. " not in prompt(r, mode="direct")
        assert "effort" not in prompt(r, mode="no_cue")
        for i in range(4):
            letter = "ABCD"[(r["key"] - i) % 4]
            assert f"{letter}. {r['options'][r['key']]}" in prompt(r, i)


def test_rotation():
    x = np.eye(4) * 100
    pooled, answers = rotations([np.roll(x, -j, axis=1) for j in range(4)])
    assert np.array_equal(answers, np.tile(np.arange(4), (4, 1)))
    assert metrics(pooled, np.arange(4))["correct"] == 4
    assert np.allclose(rotations([x] * 4)[0], 0.25)


def test_confidence():
    r = metrics(probabilities([[0] * 4]), [1])
    assert (
        r["ece5"] == 0.25
        and r["brier"] == 0.75
        and r["nll"] == pytest.approx(np.log(4))
    )
    with pytest.raises(ValueError):
        probabilities([[1, 2, 3, float("nan")]])


def test_no_leakage():
    rows = items()
    x = np.eye(4)[[r["key"] for r in rows]]
    scores = {f"order{i}": np.roll(x, -i, axis=1) for i in range(4)}
    scores["global"] = -x
    r = {"items": rows, "scores": scores, "direct": ["?"] * N, "lens": [x]}
    summary = summarize(r)
    assert summary["always_correct"] == 64 and summary["direct_correct"] == 0
    assert (
        summary["conditional_n"] == 64
        and summary["conditions"]["conditional"]["losses"] == 64
    )
    for v in rows[32:]:
        v["key"] = (v["key"] + 1) % 4
    assert summarize(r)["temperature"] == summary["temperature"]
