import numpy as np
import pytest

from weightlab.contextual import grade, match, questions


def test_solutions():
    rows = questions()
    assert len({r["prompt"] for r in rows}) == 32
    assert [sum(r["key"] == k for r in rows) for k in range(4)] == [8] * 4
    for i, row in enumerate(rows):
        a, b, c = 13 + i, 3 + i % 7, 2 + i % 5
        expected = [a + b - c, a + b * c, (2 * b + c) * (c + 1) // 2, a + b * c][i % 4]
        assert len(set(row["options"])) == 4 and row["options"][row["key"]] == expected


def test_margin():
    r = grade([[1, 4, 2, 0], [0, 2, 4, 3]], [1, 0])
    assert r["margins"] == [2, -4] and r["correct"] == 1


@pytest.mark.parametrize("bad", [[1, 2, 3], [1, 2, 3, float("nan")]])
def test_reject(bad):
    with pytest.raises(ValueError):
        grade([bad], [1])


def test_matching():
    norms = np.array([3.0, 4.0, 2.0, 0.1])
    pairs = match(norms, [7, 6, 10, 7], 0, 0.9)
    assert [i for i, _ in pairs] == [1, 2]
    for i, factor in pairs:
        assert norms[i] * (1 - factor) == pytest.approx(0.3)
