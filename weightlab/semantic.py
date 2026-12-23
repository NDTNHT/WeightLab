"""Grade direct answers, never programs, across matched variants of each question."""

import ast
import json
import operator
import re
from fractions import Fraction
from itertools import combinations, pairwise
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, validate_call

Name = Annotated[str, Field(strict=True, min_length=1, max_length=96, pattern=r"\S")]
Text = Annotated[str, Field(strict=True, max_length=4096)]
Kind = Literal[
    "numeric", "expression", "fact", "structured", "execution", "ordering", "constraint"
]


class Constraint(BaseModel):
    """Compare two variable names in a finite-domain assignment."""

    model_config = ConfigDict(extra="forbid")
    left: Name
    op: Literal["==", "!=", "<", "<=", ">", ">="]
    right: Name


class SemanticItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item_id: Name
    kind: Kind
    expected: Text
    variants: Annotated[dict[Name, Text], Field(min_length=1, max_length=32)]
    aliases: Annotated[list[Text], Field(max_length=16)] = []
    before: Annotated[list[tuple[Name, Name]], Field(max_length=128)] = []
    domains: Annotated[
        dict[
            Name,
            Annotated[
                list[Name | Annotated[int, Field(strict=True, ge=-(2**53), le=2**53)]],
                Field(min_length=1, max_length=64),
            ],
        ],
        Field(max_length=64),
    ] = {}
    constraints: Annotated[list[Constraint], Field(max_length=128)] = []
    abs_tol: Annotated[float, Field(strict=True, ge=0, le=1e30)] = 0.0
    rel_tol: Annotated[float, Field(strict=True, ge=0, lt=1)] = 0.0


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _number(text):
    if len(text) > 128 or not re.fullmatch(
        r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]{1,3})?", text
    ):
        raise ValueError("Expected a bounded decimal number")
    return Fraction(text)


def _expression(text):
    if len(text) > 256 or not re.fullmatch(r"[0-9.eE+*/() \t-]+", text):
        raise ValueError("Expected bounded arithmetic")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError("Invalid arithmetic syntax") from exc
    if sum(1 for _ in ast.walk(tree)) > 96:
        raise ValueError("Expression exceeds 96 AST nodes")

    def visit(node):
        if isinstance(node, ast.Constant):
            return _number(ast.get_source_segment(text, node))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if not isinstance(node, ast.BinOp) or type(node.op) not in (*_BINARY, ast.Pow):
            raise ValueError("Unsupported arithmetic")
        left, right = visit(node.left), visit(node.right)
        if isinstance(node.op, ast.Pow) and right.denominator == 1 and abs(right) <= 16:
            value = left ** int(right)
        elif type(node.op) in _BINARY:
            value = _BINARY[type(node.op)](left, right)
        else:
            raise ValueError("Unsupported operator or exponent")
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > 4096:
            raise ValueError("Intermediate exceeds 4096 bits")
        return value

    try:
        return visit(tree.body)
    except ZeroDivisionError as exc:
        raise ValueError("Division by zero") from exc


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return obj


def _json(text):
    try:
        return json.loads(
            text,
            object_pairs_hook=_unique,
            parse_int=_number,
            parse_float=_number,
            parse_constant=_number,
        )
    except RecursionError as exc:
        raise ValueError("Excessive JSON nesting") from exc


def _typed(value, depth=0):
    # Keep JSON booleans distinct from 0 and 1 even inside nested arrays.
    if depth > 16:
        raise ValueError("JSON depth exceeds 16")
    if isinstance(value, dict):
        return {k: _typed(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [_typed(v, depth + 1) for v in value]
    return type(value), value


def _order(text):
    order = _json(text)
    if (
        not isinstance(order, list)
        or not 1 <= len(order) <= 128
        or not all(isinstance(x, str) and x.strip() and len(x) <= 96 for x in order)
        or len(set(order)) != len(order)
    ):
        raise ValueError("Expected 1–128 distinct nonblank ordering IDs")
    return order


def _fact(text):
    value = " ".join(text.casefold().split())
    if not value:
        raise ValueError("Empty fact")
    return value


def _assignment_grader(item):
    if not item.domains:
        raise ValueError("Assignment requires finite domains")
    domains = {k: set(values) for k, values in item.domains.items()}
    ops = {
        "==": operator.eq,
        "!=": operator.ne,
        "<": operator.lt,
        "<=": operator.le,
        ">": operator.gt,
        ">=": operator.ge,
    }
    for rule in item.constraints:
        if rule.left not in domains or rule.right not in domains:
            raise ValueError("Unknown constraint variable")
        if rule.op not in ("==", "!=") and any(
            isinstance(v, str) for v in domains[rule.left] | domains[rule.right]
        ):
            raise ValueError("Ordered comparisons require integer domains")

    def grade(text):
        value = _json(text)
        if not isinstance(value, dict) or not all(
            isinstance(v, (str, Fraction)) for v in value.values()
        ):
            raise ValueError("Expected a JSON assignment of strings or numbers")
        return value, (
            value.keys() == domains.keys()
            and all(v in domains[k] for k, v in value.items())
            and all(ops[r.op](value[r.left], value[r.right]) for r in item.constraints)
        )

    if not grade(item.expected)[1]:
        raise ValueError("Expected assignment must satisfy all domains and constraints")
    return grade


def _grader(item):
    kind = item.kind
    if (
        (item.aliases and kind != "fact")
        or (item.before and kind != "ordering")
        or ((item.domains or item.constraints) and kind != "constraint")
        or ((item.abs_tol or item.rel_tol) and kind not in ("numeric", "expression"))
    ):
        raise ValueError("Inapplicable grading options")
    if kind in ("numeric", "expression"):
        parse = _number if kind == "numeric" else _expression
        target = parse(item.expected.strip())
        atol, rtol = Fraction(str(item.abs_tol)), Fraction(str(item.rel_tol))

        def same(x, y):
            return abs(x - y) <= max(atol, rtol * max(abs(x), abs(y)))

        def grade(text):
            value = parse(text.strip())
            return value, same(value, target)

        return grade, same
    if kind == "fact":
        target = _fact(item.expected)
        accepted = {target, *map(_fact, item.aliases)}

        def grade(text):
            value = _fact(text)
            return (target, True) if value in accepted else (value, False)

    elif kind == "constraint":
        grade = _assignment_grader(item)
    elif kind == "ordering":
        target = _order(item.expected)
        edges = item.before or list(pairwise(target))

        def grade(text):
            value = _order(text)
            pos = {name: i for i, name in enumerate(value)}
            return value, pos.keys() == set(target) and all(
                a in pos and b in pos and pos[a] < pos[b] for a, b in edges
            )

        if not grade(item.expected)[1]:
            raise ValueError("Expected order must satisfy all before constraints")
    elif kind == "execution":

        def grade(text):
            record = _json(text)
            if (
                not isinstance(record, dict)
                or record.keys() != {"isolated", "exit_code", "stdout"}
                or record["isolated"] is not True
                or not isinstance(record["stdout"], str)
                or not isinstance(record["exit_code"], Fraction)
                or record["exit_code"].denominator != 1
            ):
                raise ValueError("Expected isolated execution record")
            if record["exit_code"] != 0:
                raise ValueError("Unsuccessful execution")
            return record["stdout"], record["stdout"] == item.expected
    else:
        target = _typed(_json(item.expected))

        def grade(text):
            value = _typed(_json(text))
            return value, value == target

    return grade, operator.eq


@validate_call
def semantic_answer_consistency(
    items: Annotated[list[SemanticItem], Field(min_length=1, max_length=128)],
) -> dict[str, object]:
    """Grade direct answer strings by item and measure within-item pair agreement independently of correctness. Execution accepts external records only; never runs code."""
    if len({item.item_id for item in items}) != len(items):
        raise ValueError("Duplicate item ID")
    if sum(len(item.variants) for item in items) > 1024:
        raise ValueError("At most 1024 answers per call")
    rows = []
    rates = []
    for item in items:
        try:
            grade, same = _grader(item)
        except ValueError as exc:
            raise ValueError(
                f"Invalid reference or rubric for {item.item_id}: {exc}"
            ) from exc
        scores = {}
        invalid = []
        values = []
        for name, text in item.variants.items():
            try:
                value, scores[name] = grade(text)
                values.append(value)
            except ValueError:
                scores[name] = False
                invalid.append(name)
        n = len(scores)
        pairs = n * (n - 1) // 2
        agreeing = sum(same(a, b) for a, b in combinations(values, 2))
        if pairs:
            rates.append(agreeing / pairs)
        rows.append(
            {
                "item_id": item.item_id,
                "kind": item.kind,
                "correct": scores,
                "invalid_variants": invalid,
                "accuracy": sum(scores.values()) / n,
                "pairs": pairs,
                "agreeing_pairs": agreeing,
                "pair_agreement": agreeing / pairs if pairs else None,
                "all_correct": all(scores.values()),
            }
        )
    return {
        "item_count": len(items),
        "answer_count": sum(len(i.variants) for i in items),
        "invalid_count": sum(len(r["invalid_variants"]) for r in rows),
        "mean_item_accuracy": sum(r["accuracy"] for r in rows) / len(rows),
        "compared_items": len(rates),
        "mean_pair_agreement": sum(rates) / len(rates) if rates else None,
        "items": rows,
    }
