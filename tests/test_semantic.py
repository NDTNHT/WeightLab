import json

import pytest

from weightlab.semantic import semantic_answer_consistency as score


def row(kind, expected, *answers, **options):
    return dict(
        item_id=kind,
        kind=kind,
        expected=expected,
        variants={str(i): a for i, a in enumerate(answers)},
        **options,
    )


def test_accuracy_is_not_agreement():
    result = score(
        [
            row("fact", "New York", "nyc", "NEW  York", "Boston", aliases=["NYC"]),
            row("numeric", "42", "43", "43.0"),
            row("expression", "0.3", "0.1+0.2"),
        ]
    )
    assert result["mean_item_accuracy"] == pytest.approx((2 / 3 + 1) / 3)
    assert result["mean_pair_agreement"] == pytest.approx(2 / 3)
    assert result["items"][1]["accuracy"] == 0
    assert result["items"][2]["pair_agreement"] is None
    json.dumps(result, allow_nan=False)


def test_numbers_and_nontransitive_tolerance():
    result = score(
        [
            row("numeric", "1", "0.9", "1", "1.1", abs_tol=0.1),
            row("expression", "1/4", "2**-2", "-(2-3)/4", "25e-2"),
        ]
    )
    assert all(i["all_correct"] for i in result["items"])
    assert result["items"][0]["agreeing_pairs"] == 2
    assert (
        score([row("numeric", "9007199254740992", "9007199254740993")])[
            "mean_item_accuracy"
        ]
        == 0
    )


@pytest.mark.parametrize(
    "bad",
    [
        "1/0",
        '__import__("os")',
        "2**10000000",
        "9**9**9",
        "1e99999",
        "2//1",
        "nan",
        "1+" * 60 + "1",
        "((1e999)**16)**16",
        "()",
        "1+",
    ],
)
def test_bad_expression_counts_as_failure(bad):
    result = score([row("expression", "1", bad, bad)])
    assert result["invalid_count"] == 2
    assert result["mean_pair_agreement"] == 0
    with pytest.raises(ValueError):
        score([row("expression", bad, "0")])


def test_structured_json_types_and_duplicates():
    r = score(
        [
            row(
                "structured",
                '{"a":[true],"b":1}',
                '{"b":1.0,"a":[true]}',
                '{"a":[1],"b":1}',
                '{"a":0,"a":1}',
                "[NaN]",
                "[" * 50 + "]" * 50,
            )
        ]
    )
    assert r["invalid_count"] == 3
    assert r["mean_item_accuracy"] == 0.2


def test_external_results_only():
    record = {"isolated": True, "exit_code": 0, "stdout": "42"}
    outputs = [
        json.dumps(record | extra)
        for extra in [
            {},
            {"isolated": False},
            {"exit_code": False},
            {"exit_code": 1},
            {"stdout": "41"},
            {"code": "print(42)"},
        ]
    ]
    result = score([row("execution", "42", *outputs)])
    assert result["invalid_count"] == 4
    assert result["mean_item_accuracy"] == 1 / 6


def test_orderings_must_be_permutations_and_respect_edges():
    a, b = '["a","b","c"]', '["b","a","c"]'
    result = score(
        [
            row(
                "ordering",
                a,
                a,
                b,
                '["a","c"]',
                '["a","a","c"]',
                '["c","a","b"]',
                before=[["a", "c"]],
            )
        ]
    )
    assert result["mean_item_accuracy"] == 0.4
    assert result["mean_pair_agreement"] == 0
    assert score([row("ordering", a, b)])["mean_item_accuracy"] == 0
    with pytest.raises(ValueError):
        score([row("ordering", a, b, before=[["a", "c"], ["c", "a"]])])


def test_assignment_constraints_allow_multiple_solutions():
    valid = '{"x":1,"y":2,"a":"blue","b":"red"}'
    options = {
        "domains": {
            "x": [1, 2],
            "y": [2, 3],
            "a": ["red", "blue"],
            "b": ["red", "blue"],
        },
        "constraints": [
            {"left": "x", "op": "<", "right": "y"},
            {"left": "a", "op": "!=", "right": "b"},
        ],
    }
    result = score(
        [
            row(
                "constraint",
                valid,
                valid,
                '{"x":2,"y":3,"b":"blue","a":"red"}',
                valid.replace("blue", "red"),
                valid.replace("1", "2"),
                valid.replace("1", "0"),
                valid.replace("1", "true"),
                "{}",
                **options,
            )
        ]
    )
    assert result["mean_item_accuracy"] == 2 / 7
    assert result["mean_pair_agreement"] == 0
    assert result["invalid_count"] == 1
    with pytest.raises(ValueError, match="Expected assignment"):
        score([row("constraint", "{}", valid, **options)])
    for name in ["missing", "a"]:
        options["constraints"][0]["left"] = name
        with pytest.raises(ValueError):
            score([row("constraint", valid, valid, **options)])


def test_bounds_and_ids():
    item = row("numeric", "0", "1")
    for items in [
        [],
        [item, item],
        [item | {"rel_tol": float("nan")}],
        [row("numeric", "0", True)],
        [row("fact", "x", "y" * 4097)],
        [row("fact", "x", *["x"] * 33)],
        [row("fact", "x", "y", abs_tol=1)],
    ]:
        with pytest.raises(ValueError):
            score(items)
