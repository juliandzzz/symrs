"""Exact expression interchange and configurable text display."""

from xml.etree import ElementTree

import pytest
import symrs
from symrs import E, FormatOptions, ParseMode, PrintMode, Symbol, parse
from symrs.interop import parse_mathematica, to_mathematica, to_mathml


def test_mathematica_round_trip_preserves_contexts_and_implicit_products():
    text = "Cos[test`x] (test`a + test`b)^2"
    expr = parse_mathematica(text)

    assert expr == parse(text, ParseMode.Mathematica)
    assert expr == parse(text, mode=ParseMode.Mathematica)
    rendered = expr.to_mathematica()
    assert all(f"test`{name}" in rendered for name in ("x", "a", "b"))
    assert "Cos[test`x]" in rendered
    assert parse_mathematica(rendered) == expr
    assert to_mathematica(expr) == rendered
    assert expr.format(mode=PrintMode.Mathematica) == rendered
    assert format(expr, "mathematica") == rendered


def test_exact_standard_parser_is_distinct_from_ergonomic_input():
    assert parse("x**2 + 1") == parse("x^2 + 1", ParseMode.Standard)
    assert parse(text="x**2 + 1", mode=ParseMode.Standard) == E("x^2 + 1")
    with pytest.raises(ValueError):
        parse("Cos[x]", ParseMode.Standard)
    assert E("1/2") * 2 == 1


def test_cas_display_options_match_keywords_and_allow_overrides():
    expr = 1234567 * Symbol("test::format_x") ** 2
    options = FormatOptions(
        show_namespaces=False,
        multiplication_operator=" · ",
        num_exp_as_superscript=True,
        number_thousands_separator="_",
    )

    assert expr.format(format_options=options) == "1_234_567 · format_x²"
    assert (
        expr.format(
            show_namespaces=False,
            multiplication_operator=" · ",
            num_exp_as_superscript=True,
            number_thousands_separator="_",
        )
        == "1_234_567 · format_x²"
    )
    assert expr.format(format_options=options, show_namespaces=True) == (
        "1_234_567 · test::format_x²"
    )
    assert FormatOptions().multiplication_operator == "*"
    assert options.number_thousands_separator == "_"


def test_symrs_display_preserves_legacy_domains_and_configured_print_hooks():
    inverse = Symbol("m6_guard::guard_x") ** -1
    assert "where nonzero(m6_guard::guard_x)" in inverse.format()
    assert "where" not in inverse.format(format_options=FormatOptions())

    def print_head(expr, *, mode):
        assert expr.function_args() == [E(2)]
        assert mode == PrintMode.Symrs
        return "custom"

    expr = 2 * Symbol("m6_configured_print", print=print_head)(2)
    assert expr.format(multiplication_operator="SymrsPlaceholder") == (
        "2SymrsPlaceholdercustom"
    )
    assert parse_mathematica(expr.to_mathematica()) == expr


def test_mathml_export_is_parseable_and_escapes_symbol_text():
    expr = Symbol("xml<&") ** 2 + E("1/3")
    rendered = to_mathml(expr)
    ns = {"m": "http://www.w3.org/1998/Math/MathML"}
    root = ElementTree.fromstring(rendered)

    assert root.tag == f"{{{ns['m']}}}math"
    mi = root.find(".//m:msup/m:mi", ns)
    assert mi is not None and mi.text == "xml<&"
    assert root.find(".//m:mfrac", ns) is not None
    assert expr.to_mathml() == rendered
    assert expr.format(mode=PrintMode.MathML) == rendered
    assert expr.format(mode="MathML") == rendered
    with pytest.raises(ValueError, match="display options require Symrs"):
        expr.format(mode=PrintMode.MathML, show_namespaces=False)


@pytest.mark.parametrize(
    "name",
    ["ParseMode", "FormatOptions", "parse"],
)
def test_expression_io_exports_share_the_core_api(name):
    assert getattr(symrs, name) is getattr(symrs.core, name)
    assert name in symrs.__all__


@pytest.mark.parametrize("name", ["parse_mathematica", "to_mathematica", "to_mathml"])
def test_format_converters_belong_to_interop(name):
    assert name in symrs.interop.__all__
    assert not hasattr(symrs.core, name)
    assert not hasattr(symrs, name)
