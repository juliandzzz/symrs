"""Tests for the offline Rubi Mathematica rule reader."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rubi_syntax import ParseError, parse_rules, read_rules


def name(text: str):
    return ("name", text)


def integer(value: int):
    return ("integer", value)


def blank(blank_name: str, optional: bool = False, type_name: str | None = None):
    return ("blank", blank_name, optional, type_name)


def call(head: str, *arguments):
    return ("call", head, tuple(arguments))


def write_rules(tmp_path: Path, lines: list[str]) -> Path:
    path = tmp_path / "rules.m"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_nested_comments_preserve_physical_lines(tmp_path: Path) -> None:
    path = write_rules(
        tmp_path,
        [
            "(* outer",
            "   (* nested",
            "      comment *)",
            "   still comment *)",
            "Int[x_, x_Symbol] := x",
        ],
    )
    rules = list(read_rules(path))
    assert len(rules) == 1
    assert rules[0].line == 5
    assert rules[0].lhs == call("Int", blank("x"), blank("x", False, "Symbol"))
    assert rules[0].rhs == name("x")
    assert rules[0].guard is None


def test_simple_rule_ast_is_exact(tmp_path: Path) -> None:
    path = write_rules(tmp_path, ["Int[x_^2, x_Symbol] := x^3/3"])
    rule = parse_rules(path)[0]
    assert rule.lhs == call(
        "Int",
        call("Power", blank("x"), integer(2)),
        blank("x", False, "Symbol"),
    )
    assert rule.rhs == call("Divide", call("Power", name("x"), integer(3)), integer(3))
    assert rule.guard is None


def test_typed_and_optional_blanks(tmp_path: Path) -> None:
    path = write_rules(
        tmp_path,
        ["Int[a_. + b_.*x_^n_, x_Symbol] := 0"],
    )
    lhs = parse_rules(path)[0].lhs
    integrand = lhs[2][0]
    assert integrand == call(
        "Plus",
        blank("a", True),
        call("Times", blank("b", True), call("Power", blank("x"), blank("n"))),
    )
    assert lhs[2][1] == blank("x", False, "Symbol")


def test_bare_blank_uses_empty_name(tmp_path: Path) -> None:
    path = write_rules(tmp_path, ["Int[_, x_Symbol] := 0"])
    assert parse_rules(path)[0].lhs[2][0] == blank("")


def test_implicit_multiplication_and_precedence(tmp_path: Path) -> None:
    path = write_rules(
        tmp_path,
        ["Int[2 x_ + (a_ + b_)*c_, x_Symbol] := a + b*c^2"],
    )
    rule = parse_rules(path)[0]
    assert rule.lhs[2][0] == call(
        "Plus",
        call("Times", integer(2), blank("x")),
        call("Times", call("Plus", blank("a"), blank("b")), blank("c")),
    )
    assert rule.rhs == call(
        "Plus",
        name("a"),
        call("Times", name("b"), call("Power", name("c"), integer(2))),
    )


def test_power_is_right_associative(tmp_path: Path) -> None:
    path = write_rules(tmp_path, ["Int[x_^y_^z_, x_Symbol] := 0"])
    integrand = parse_rules(path)[0].lhs[2][0]
    assert integrand == call("Power", blank("x"), call("Power", blank("y"), blank("z")))


def test_subtract_negate_divide_and_star(tmp_path: Path) -> None:
    path = write_rules(
        tmp_path,
        [
            "Int[u_ \\[Star] v_, x_Symbol] := -u^2/v + u*v",
            "Int[u_ - v_, x_Symbol] := 0",
        ],
    )
    rules = parse_rules(path)
    assert rules[0].lhs[2][0] == call("Star", blank("u"), blank("v"))
    assert rules[0].rhs == call(
        "Plus",
        call("Divide", call("Negate", call("Power", name("u"), integer(2))), name("v")),
        call("Times", name("u"), name("v")),
    )
    assert rules[1].lhs[2][0] == call("Subtract", blank("u"), blank("v"))


def test_calls_lists_and_parentheses(tmp_path: Path) -> None:
    path = write_rules(
        tmp_path,
        ["Int[f[x_, {a_, b_}], x_Symbol] := g[{1, 2}]"],
    )
    rule = parse_rules(path)[0]
    assert rule.lhs[2][0] == call(
        "f",
        blank("x"),
        call("List", blank("a"), blank("b")),
    )
    assert rule.rhs == call("g", call("List", integer(1), integer(2)))


def test_comparison_and_logical_guard_heads(tmp_path: Path) -> None:
    path = write_rules(
        tmp_path,
        ["Int[x_, x_Symbol] := x /; (a < b || c >= d) && Not[e === f]"],
    )
    guard = parse_rules(path)[0].guard
    assert guard == call(
        "And",
        call(
            "Or",
            call("Less", name("a"), name("b")),
            call("GreaterEqual", name("c"), name("d")),
        ),
        call("Not", call("SameQ", name("e"), name("f"))),
    )


def test_multiline_rule_reports_starting_line(tmp_path: Path) -> None:
    path = write_rules(
        tmp_path,
        [
            "(* heading *)",
            "Int[",
            "  x_ +",
            "  y_, x_Symbol",
            "] := x + y",
        ],
    )
    rule = parse_rules(path)[0]
    assert rule.line == 2
    assert rule.lhs[2][0] == call("Plus", blank("x"), blank("y"))
    assert rule.rhs == call("Plus", name("x"), name("y"))


def test_guard_on_following_unindented_lines(tmp_path: Path) -> None:
    path = write_rules(
        tmp_path,
        [
            "Int[x_, x_Symbol] := x /;",
            "FreeQ[x, y] && x != 0",
            "Int[y_, x_Symbol] := y",
        ],
    )
    rules = parse_rules(path)
    assert [rule.line for rule in rules] == [1, 3]
    assert rules[0].guard == call(
        "And",
        call("FreeQ", name("x"), name("y")),
        call("Unequal", name("x"), integer(0)),
    )


def test_non_int_statements_are_ignored(tmp_path: Path) -> None:
    path = write_rules(
        tmp_path,
        [
            "Clear[Int]",
            "If[TrueQ[$LoadShowSteps],",
            '  Int[u_, x_Symbol] := ShowStep["x"]]',
            "Int[x_, x_Symbol] := x",
        ],
    )
    rules = parse_rules(path)
    assert len(rules) == 1
    assert rules[0].line == 4


def test_multiline_string_in_ignored_statement_does_not_shift_lines(
    tmp_path: Path,
) -> None:
    path = write_rules(
        tmp_path,
        [
            "If[TrueQ[$LoadShowSteps],",
            '  ShowStep["first line',
            'second line"]]',
            "Int[x_, x_Symbol] := x",
        ],
    )
    rules = parse_rules(path)
    assert len(rules) == 1
    assert rules[0].line == 4


def test_commented_out_rule_is_not_emitted(tmp_path: Path) -> None:
    path = write_rules(
        tmp_path,
        ["(* Int[x_, x_Symbol] := x *)", "Int[y_, x_Symbol] := y"],
    )
    rules = parse_rules(path)
    assert len(rules) == 1
    assert rules[0].line == 2


def test_unsupported_statements_are_reported_and_never_yielded(tmp_path: Path) -> None:
    path = write_rules(
        tmp_path,
        [
            "Int[x_ + 1.5, x_Symbol] := 0",
            'Int[x_ + "s", x_Symbol] := 0',
            "Int[x__, x_Symbol] := 0",
            "Int[F_[x_], x_Symbol] := 0",
            "Int[x_, x_Symbol] := x",
        ],
    )
    issues = []
    rules = list(read_rules(path, issues=issues))
    assert [rule.line for rule in rules] == [5]
    assert [issue.line for issue in issues] == [1, 2, 3, 4]
    assert [issue.message for issue in issues] == [
        "unsupported real literal",
        "unsupported string literal",
        "unsupported pattern sequence blank",
        "only symbol-headed function calls are supported",
    ]
    with pytest.raises(ParseError, match="unsupported real literal"):
        parse_rules(path)


def test_reading_is_deterministic(tmp_path: Path) -> None:
    path = write_rules(
        tmp_path,
        ["Int[x_^2, x_Symbol] := x^3/3", "Int[x_, x_Symbol] := x^2/2"],
    )
    assert list(read_rules(path)) == list(read_rules(path))


def test_crlf_and_bom_do_not_shift_rule_lines(tmp_path: Path) -> None:
    path = tmp_path / "rules.m"
    path.write_bytes("\ufeff(* first *)\r\nInt[x_, x_Symbol] := x\r\n".encode("utf-8"))
    rule = parse_rules(path)[0]
    assert rule.line == 2
