from collections import Counter

import pytest

from weightlab.confirm import DOMAINS, ELEMENTS, bank, paired, rotate


def test_bank():
    dev, test = bank()
    assert [len(dev), len(test)] == [64, 448]
    assert len({v["stem"] for v in dev + test}) == 512
    assert len(set(ELEMENTS)) == 118 and ELEMENTS[78] == "Au"
    for split in [dev, test]:
        for domain in DOMAINS:
            assert Counter(
                v["key"] for v in split if v["domain"] == domain
            ) == dict.fromkeys(range(4), len(split) // 16)
        for v in split:
            r = rotate(v)
            assert (
                len(set(v["options"])) == 4
                and r["options"][r["key"]] == v["options"][v["key"]]
            )


def test_pair():
    assert paired([0] * 5, [1] * 5, [1] * 4 + [0]) == {
        "repairs": 4,
        "losses": 1,
        "changes": 5,
        "p": 0.375,
    }
    assert paired([0], [0], [0])["p"] == 1
    with pytest.raises(ValueError):
        paired([0], [], [0])
