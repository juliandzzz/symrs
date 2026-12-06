"""Structural and corpus tests for the full Rubi reader."""

import os
from pathlib import Path

import pytest

from rubi_syntax import ParseError, parse_rules, read_rules


def name(text):
    return ("name", text)


def integer(value):
    return ("integer", value)


def blank(text, kind=None):
    return ("blank", text, False, kind)


def call(head, *args):
    return ("call", head, args)


def write_rules(tmp_path, source):
    path = tmp_path / "rules.m"
    path.write_text(source, encoding="utf-8")
    return path


def test_full_syntax_preserves_local_conditions(tmp_path):
    path = write_rules(
        tmp_path,
        "Int[u_, x_Symbol] := With[{a = u[[1]]},\n"
        "  Module[{v}, v := a; v /; LocalQ[v]]] /; FreeQ[u, x]\n",
    )

    (rule,) = parse_rules(path, full=True)

    assert rule.rhs == call(
        "With",
        call("List", call("Set", name("a"), call("Part", name("u"), integer(1)))),
        call(
            "Module",
            call("List", name("v")),
            call(
                "CompoundExpression",
                call("SetDelayed", name("v"), name("a")),
                call("Condition", name("v"), call("LocalQ", name("v"))),
            ),
        ),
    )
    assert rule.guard == call("FreeQ", name("u"), name("x"))


def test_full_syntax_preserves_composite_patterns(tmp_path):
    path = write_rules(
        tmp_path,
        "Int[h[(u_?NumericQ):1, pat:(_Integer | _Rational | 0), z__, ___Symbol],"
        " x_Symbol] /; ValidQ[x] := u /; PositiveQ[u]",
    )

    (rule,) = parse_rules(path, full=True)

    assert rule.lhs == call(
        "Int",
        call(
            "h",
            call(
                "Optional",
                call("PatternTest", blank("u"), name("NumericQ")),
                integer(1),
            ),
            call(
                "Pattern",
                name("pat"),
                call(
                    "Alternatives",
                    blank("", "Integer"),
                    blank("", "Rational"),
                    integer(0),
                ),
            ),
            call("Pattern", name("z"), call("BlankSequence")),
            call("BlankNullSequence", name("Symbol")),
        ),
        blank("x", "Symbol"),
    )
    assert rule.guard == call(
        "And", call("ValidQ", name("x")), call("PositiveQ", name("u"))
    )


def test_full_syntax_retains_pure_functions_and_replacements(tmp_path):
    path = write_rules(
        tmp_path,
        "Int[u_, x_Symbol] := x /. p_?(# > 0 &) :> (#2 + f[##] &)[u] /; P[p]",
    )

    (rule,) = parse_rules(path, full=True)

    predicate = call("Function", call("Greater", call("Slot", integer(1)), integer(0)))
    replacement = call(
        "Function",
        call(
            "Plus",
            call("Slot", integer(2)),
            call("f", call("SlotSequence", integer(1))),
        ),
    )
    assert rule.rhs == call(
        "ReplaceAll",
        name("x"),
        call(
            "RuleDelayed",
            call("PatternTest", blank("p"), predicate),
            call("Condition", call(replacement, name("u")), call("P", name("p"))),
        ),
    )
    assert rule.guard is None


def test_full_syntax_normalizes_derivative_shorthand(tmp_path):
    path = write_rules(
        tmp_path,
        "Int[f_''[x_] g_[x_], x_Symbol] := Derivative[2][f][x]",
    )

    (rule,) = parse_rules(path, full=True)

    derivative = call("Derivative", integer(2))
    assert rule.lhs == call(
        "Int",
        call(
            "Times",
            call(call(derivative, blank("f")), blank("x")),
            call(blank("g"), blank("x")),
        ),
        blank("x", "Symbol"),
    )
    assert rule.rhs == call(call(derivative, name("f")), name("x"))


def test_full_syntax_distinguishes_optional_blanks_and_real_literals(tmp_path):
    path = write_rules(
        tmp_path,
        r'Int[(b_.*x_^2.)^p_, x_Symbol] := F[.5*^+2, "quoted: \"s\"\n"]',
    )

    (rule,) = parse_rules(path, full=True)

    assert rule.lhs[2][0] == call(
        "Power",
        call(
            "Times",
            ("blank", "b", True, None),
            call("Power", blank("x"), ("real", "2.")),
        ),
        blank("p"),
    )
    assert rule.rhs == call("F", ("real", ".5*^+2"), ("string", 'quoted: "s"\n'))


def test_only_non_display_fallbacks_are_selected_in_source_order(tmp_path):
    path = write_rules(
        tmp_path,
        "(* Int[z_, x_] := Hidden[] (* Int[y_, x_] := Nested[] *) *)\n"
        "Int[a_, x_] := First[]\n"
        "If[TrueQ[$LoadShowSteps],\n"
        '  Int[b_, x_] := ShowStep["x, y", "Int[z_, x_] := Fake[]"],\n'
        "  Int[b_, x_] := Plain[]]\n"
        "If[TrueQ[$LoadShowSteps], Int[c_, x_] := ShowStep[]]\n"
        "If[OtherFlag, Display[], Int[d_, x_] := Ignored[]]\n"
        "If[TrueQ[$LoadShowSteps], Display[], Int[e_, x_] := PlainInline[]]\n"
        "Int[f_, x_] := Last[]\n",
    )

    strict = parse_rules(path, full=True)
    fallback_lines = []
    with_fallbacks = list(
        read_rules(
            path,
            full=True,
            include_step_fallbacks=True,
            step_fallback_lines=fallback_lines,
        )
    )

    assert [rule.line for rule in strict] == [2, 9]
    assert [rule.line for rule in with_fallbacks] == [2, 5, 8, 9]
    assert fallback_lines == [5, 8]
    assert [rule.rhs[1] for rule in with_fallbacks] == [
        "First",
        "Plain",
        "PlainInline",
        "Last",
    ]


def test_full_syntax_preserves_comparison_chains(tmp_path):
    path = write_rules(tmp_path, "Int[u_, x_Symbol] := u /; 3 <= u <= 4 && 0 < x <= 2")

    (rule,) = parse_rules(path, full=True)

    assert rule.guard == call(
        "And",
        call("LessEqual", integer(3), name("u"), integer(4)),
        call(
            "Inequality",
            integer(0),
            name("Less"),
            name("x"),
            name("LessEqual"),
            integer(2),
        ),
    )


def test_full_syntax_application_forms(tmp_path):
    path = write_rules(
        tmp_path,
        "Int[u_, x_Symbol] := {f @ g @ x, x // f // g, f @@ x, (f[#] &) /@ x}",
    )

    (rule,) = parse_rules(path, full=True)

    assert rule.rhs == call(
        "List",
        call("f", call("g", name("x"))),
        call("g", call("f", name("x"))),
        call("Apply", name("f"), name("x")),
        call("Map", call("Function", call("f", call("Slot", integer(1)))), name("x")),
    )


def test_full_syntax_reports_eof_column_on_physical_line(tmp_path):
    assignment = "Int[x_, x_Symbol] :="
    path = write_rules(tmp_path, f"(* comment *)\n\n{assignment}\n")

    with pytest.raises(ParseError, match="expected an expression") as caught:
        parse_rules(path, full=True)

    assert (caught.value.line, caught.value.column) == (3, len(assignment) + 1)
    assert caught.value.source == assignment


def test_full_rubi_corpus_rule_counts():
    source = os.environ.get("RUBI_RULES_DIR")
    if not source:
        pytest.skip(
            "set RUBI_RULES_DIR to the upstream Rubi/IntegrationRules directory"
        )
    files = sorted(Path(source).rglob("*.m"))
    assert len(files) == 221

    top_level = [len(parse_rules(file, full=True)) for file in files]
    with_fallbacks = [
        len(parse_rules(file, full=True, include_step_fallbacks=True)) for file in files
    ]

    assert min(top_level) > 0
    assert sum(top_level) == 8472
    assert sum(with_fallbacks) == 8506
