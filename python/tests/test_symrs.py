"""Differential and behavioural tests for the `symrs` extension module."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
import symrs
from symrs import Expr, Symbol, func, groebner, integer, parse, rational, solve_polynomial

x = Symbol("x")
y = Symbol("y")
z = Symbol("z")


def test_symbol_identity_and_hashing() -> None:
    assert Symbol("x") == x
    assert isinstance(x, Symbol)
    assert isinstance(x, Expr)
    assert issubclass(Symbol, Expr)
    assert Symbol("x") != y
    assert hash(Symbol("x")) == hash(x)
    assert {x: 1, Symbol("x"): 2} == {x: 2}
    assert str(x) == "x" and "Expr" in repr(x)


def test_parse_roundtrip_and_atoms() -> None:
    expression = parse("x^2 + 2*x + 1")
    assert expression == x**2 + 2 * x + 1
    assert expression.kind() == "add"
    assert parse("42").as_rational() == (42, 1)
    assert rational(3, 4).as_rational() == (3, 4)
    assert integer(7) == 7
    assert parse("y").symbol_name() == "y"


def test_arithmetic_and_coercion() -> None:
    expression = ((x + 1) * (x - 1)).expand()
    assert expression == x**2 - 1
    assert (1 + x) == (x + 1)
    assert (2 * x) == (x * 2)
    assert (x / 2) == x * rational(1, 2)
    assert (2 / x) == 2 * x**-1
    assert (-x) == integer(-1) * x
    assert (x + Fraction(1, 2)) == x + rational(1, 2)
    assert x**2 != x


def test_hash_consistency_under_canonicalization() -> None:
    assert hash(x + y) == hash(y + x)
    assert hash(2 * x * y) == hash(x * y * 2)
    assert len({x + 1, 1 + x, x + 2}) == 2


def test_free_symbols_are_sorted() -> None:
    expression = parse("x + z + y*x")
    assert [symbol.symbol_name() for symbol in expression.free_symbols()] == ["x", "y", "z"]


def test_substitution() -> None:
    expression = parse("x^2 + y")
    assert expression.subs({x: 3}) == 9 + y
    assert expression.subs({"x": y}) == y**2 + y
    assert expression.subs({x: y, y: 2}) == y**2 + 2


def test_parse_and_function_construction() -> None:
    sine = func("sin", x)
    assert sine.function_name() == "sin"
    assert sine.function_args() == [x]
    assert sine == parse("sin(x)")
    assert func("f", x, y).function_args() == [x, y]


def test_differentiation_polynomial() -> None:
    expression = parse("x^3 + 2*x^2 - 5*x + 7")
    assert expression.diff(x) == 3 * x**2 + 4 * x - 5


def test_differentiation_transcendental() -> None:
    assert func("sin", x).diff(x) == func("cos", x)
    assert func("exp", x).diff(x) == func("exp", x)
    assert symrs.to_sympy(func("log", x).diff(x)) == symrs.to_sympy(x**-1)
    product = func("sin", x) * func("exp", x)
    derivative = product.diff(x)
    expected = func("exp", x) * func("sin", x) + func("exp", x) * func("cos", x)
    assert derivative == expected


def test_differentiation_chain_rule() -> None:
    expression = func("sin", x**2 + 1)
    assert expression.diff(x) == 2 * x * func("cos", x**2 + 1)


def test_expand_distributes() -> None:
    expression = (x + 1) ** 4
    expanded = expression.expand()
    assert expanded == x**4 + 4 * x**3 + 6 * x**2 + 4 * x + 1
    assert expanded.expand() == expanded
    mixed = (x + y) * (x - y)
    assert mixed.expand() == x**2 - y**2


def test_expand_non_polynomial_with_powered_sum() -> None:
    a, b = symrs.Symbol("a"), symrs.Symbol("b")
    expr = func("cos", x) * (a + b) ** 2
    expected = a**2 * func("cos", x) + 2 * a * b * func("cos", x) + b**2 * func("cos", x)
    assert expr.expand() == expected
    parsed = symrs.parse_mathematica("Cos[x] * (a + b)^2")
    assert parsed.expand() == expected
    assert (func("sin", x) * (a + b) ** 3).expand() == (
        a**3 * func("sin", x)
        + 3 * a**2 * b * func("sin", x)
        + 3 * a * b**2 * func("sin", x)
        + b**3 * func("sin", x)
    )


def test_latex_groups_nested_power_bases_for_katex() -> None:
    expr = symrs.integrate_rules(symrs.E("1 / (1 + x^4)"), x).expr
    assert expr is not None
    rendered = expr.to_latex()
    assert "}^{" not in rendered
    assert "}^{{" not in rendered
    nested = symrs.pow_rational(2, 1, 2) ** 2
    assert "}^{{" not in nested.to_latex()
    assert "}^" not in nested.to_latex()
    assert r"\text{\textbackslash}" in (symrs.S("a\\b") + 1).to_latex()
    assert r"\{" in (symrs.S("a{b") + 1).to_latex()
    assert r"\}" in (symrs.S("a}b") + 1).to_latex()
    assert r"\text{\textasciicircum}" in (symrs.S("x^2") ** 3).to_latex()
    h = symrs.S("h_katex_pow", print=lambda _e, mode: "x^{2}" if mode == symrs.PrintMode.Latex else None)
    assert (h(x) ** 3).to_latex() == "{x^{2}}^{3}"


def test_simplify_cancels_rational_common_factors() -> None:
    expression = (x**2 - 1) / (x - 1)
    simplified = expression.simplify()
    assert symrs.to_sympy(simplified.without_conditions()) == symrs.to_sympy(x + 1)
    assert simplified.conditions


def test_factor_univariate() -> None:
    expression = x**2 - 1
    factored = expression.factor(x)
    assert factored == (x - 1) * (x + 1)
    repeated = (x**2 - 1) ** 2
    assert repeated.factor(x) == (x - 1) ** 2 * (x + 1) ** 2


def test_gcd_univariate_and_multivariate() -> None:
    assert (x**2 - 1).gcd((x - 1) ** 2) == x - 1
    assert (x**2 * y).gcd(x * y**2) == x * y
    assert (x**2 - y**2).gcd(x - y) == x - y


def test_groebner_basis() -> None:
    basis = groebner([x**2 - 1, x - 1])
    assert len(basis) == 1
    assert basis[0] == x - 1
    empty = groebner([])
    assert empty == []


def test_solve_polynomial_system() -> None:
    solutions = solve_polynomial([x + y - 3, x - y - 1], [x, y])
    assert solutions == [{x: 2, y: 1}]
    single = solve_polynomial([x**2 - 4], [x])
    assert {row[x] for row in single} == {integer(2), integer(-2)}


def test_series_exp_and_sin() -> None:
    exp_series = func("exp", x).series(x, 4)
    expected_exp = 1 + x + x**2 / 2 + x**3 / 6 + x**4 / 24
    assert exp_series == expected_exp
    sin_series = func("sin", x).series(x, 5)
    expected_sin = x - x**3 / 6 + x**5 / 120
    assert sin_series == expected_sin


def test_series_geometric() -> None:
    expression = 1 / (1 - x)
    series = expression.series(x, 6)
    assert symrs.to_sympy(series.without_conditions()) == symrs.to_sympy(
        1 + x + x**2 + x**3 + x**4 + x**5 + x**6
    )


def test_limits() -> None:
    assert (func("sin", x) / x).limit(x, 0) == 1
    assert ((x**2 - 1) / (x - 1)).limit(x, 1) == 2
    assert (1 / x).limit(x, "inf") == 0
    assert (1 / x).limit(x, float("-inf")) == 0


def test_integrate_rational_arctan() -> None:
    integrand = 1 / (x**2 + 1)
    antiderivative = integrand.integrate_rational(x)
    derivative = antiderivative.diff(x)
    assert derivative == integrand


def test_integrate_rational_logarithm() -> None:
    integrand = 2 * x / (x**2 + 1)
    antiderivative = integrand.integrate_rational(x)
    assert antiderivative.diff(x) == integrand


def test_integrate_native_logarithm_by_parts() -> None:
    integrand = x * func("log", x)
    antiderivative = integrand.integrate_native(x)
    derivative = antiderivative.diff(x)
    for point in (2.0, 3.5, 7.25):
        assert derivative.eval_f64({"x": point}) == pytest.approx(
            integrand.eval_f64({"x": point}), rel=1e-12, abs=1e-12
        )


def test_eval_f64() -> None:
    expression = x**2 + func("sin", x)
    assert expression.eval_f64({"x": 2.0}) == pytest.approx(4.0 + math.sin(2.0))
    assert expression.eval_f64({x: 2.0}) == pytest.approx(4.0 + math.sin(2.0))
    assert (x + y).eval_f64({"x": 1, "y": 2}) == pytest.approx(3.0)


def test_compiled_evaluator_matches_interpreted() -> None:
    expression = (x + y) ** 3 + func("sin", x) * func("cos", y)
    compiled = expression.compile([x, y])
    assert compiled.instruction_count > 0
    assert compiled.uses_fallback is False
    for values in ({"x": 0.3, "y": -0.7}, {"x": 1.0, "y": 2.0}):
        assert compiled.eval_f64(values) == pytest.approx(expression.eval_f64(values))
        assert compiled(values) == pytest.approx(expression.eval_f64(values))


def test_compiled_evaluator_repeated_calls_are_stable() -> None:
    expression = (x**2 + 1) ** 4
    compiled = expression.compile(["x"])
    expected = expression.eval_f64({"x": 1.25})
    for _ in range(100):
        assert compiled.eval_f64({"x": 1.25}) == expected


def test_errors_are_reported() -> None:
    with pytest.raises((ValueError, TypeError)):
        rational(1, 0)
    with pytest.raises((ValueError, TypeError)):
        parse("1/0")
    with pytest.raises((ValueError, TypeError)):
        Expr(object())
    with pytest.raises((ValueError, TypeError)):
        (x * y).factor(x)


def test_sympy_roundtrip_atoms() -> None:
    sympy = pytest.importorskip("sympy")
    expressions = [
        sympy.Integer(3),
        sympy.Rational(-5, 7),
        sympy.Symbol("x"),
        sympy.Symbol("x") + sympy.Integer(2),
        sympy.Symbol("x") ** 2,
        sympy.Symbol("x") ** sympy.Rational(1, 2),
    ]
    for expression in expressions:
        assert symrs.to_sympy(symrs.from_sympy(expression)) == expression


def test_sympy_roundtrip_functions() -> None:
    sympy = pytest.importorskip("sympy")
    x_sym = sympy.Symbol("x")
    expressions = [
        sympy.sin(x_sym),
        sympy.cos(x_sym),
        sympy.tan(x_sym),
        sympy.exp(x_sym),
        sympy.log(x_sym),
        sympy.sqrt(x_sym + 1),
        sympy.atan(x_sym),
        sympy.asin(x_sym),
        sympy.acos(x_sym),
        sympy.sinh(x_sym),
        sympy.cosh(x_sym),
        sympy.tanh(x_sym),
        sympy.asinh(x_sym),
        sympy.acosh(x_sym),
        sympy.atanh(x_sym),
    ]
    for expression in expressions:
        assert symrs.to_sympy(symrs.from_sympy(expression)) == expression


def test_sympy_roundtrip_compound() -> None:
    sympy = pytest.importorskip("sympy")
    x_sym, y_sym = sympy.symbols("x y")
    expressions = [
        (x_sym + 1) ** 3,
        sympy.exp(-x_sym**2) * sympy.sin(y_sym),
        (x_sym**2 - 1) / (x_sym - 1),
        sympy.sqrt(x_sym**2 + y_sym**2 + 1),
        1 / (1 + sympy.exp(-x_sym)),
    ]
    for expression in expressions:
        assert sympy.simplify(symrs.to_sympy(symrs.from_sympy(expression)) - expression) == 0


def test_sympy_differential_derivatives() -> None:
    sympy = pytest.importorskip("sympy")
    x_sym = sympy.Symbol("x")
    expressions = [
        sympy.sin(x_sym) * sympy.exp(x_sym),
        sympy.log(1 + x_sym**2),
        sympy.atan(x_sym),
        sympy.asinh(x_sym) + sympy.sin(x_sym) ** 2,
        (x_sym**2 + 1) / (x_sym + 3),
    ]
    for expression in expressions:
        reference = sympy.diff(expression, x_sym)
        converted = symrs.from_sympy(expression)
        actual = symrs.to_sympy(converted.diff(symrs.Symbol("x")))
        assert sympy.simplify(actual - reference) == 0


def test_sympy_differential_numeric_evaluation() -> None:
    sympy = pytest.importorskip("sympy")
    x_sym = sympy.Symbol("x")
    expressions = [
        (x_sym + 1) ** 4,
        sympy.sin(x_sym) * sympy.cos(x_sym),
        sympy.exp(-x_sym**2),
    ]
    for expression in expressions:
        converted = symrs.from_sympy(expression)
        for point in (0.25, 0.5, 1.5):
            expected = float(expression.subs(x_sym, point).evalf())
            assert converted.eval_f64({"x": point}) == pytest.approx(expected, rel=1e-10)


def test_sympy_type_errors() -> None:
    sympy = pytest.importorskip("sympy")
    with pytest.raises(TypeError):
        symrs.from_sympy(sympy.Float(0.5))
    with pytest.raises(TypeError):
        symrs.to_sympy(42)


def test_pow_rational_and_sqrt() -> None:
    sympy = pytest.importorskip("sympy")
    square_root = symrs.pow_rational(x, 1, 2)
    assert square_root.kind() == "rational_pow"
    assert square_root.rational_power() == (x, 1, 2)
    assert symrs.to_sympy(square_root) == sympy.sqrt(sympy.Symbol("x"))
    assert symrs.pow_rational(integer(4), 1, 2) == 2


def test_expand_non_polynomial() -> None:
    expression = func("sin", x) * (x + 1)
    expanded = expression.expand()
    assert expanded == x * func("sin", x) + func("sin", x)


def test_factor_unit_and_zero_polynomial() -> None:
    expression = 2 * x**2 - 2
    assert expression.factor(x) == 2 * (x - 1) * (x + 1)
    assert integer(0).factor(x) == 0


def test_gcd_constant_and_polynomial() -> None:
    assert (2 * x + 2).gcd(x + 1) == x + 1
    assert integer(5).gcd(x) == 1


def test_series_with_domain_condition() -> None:
    series = func("log", 1 + x).series(x, 4)
    expected = x - x**2 / 2 + x**3 / 3 - x**4 / 4
    assert symrs.to_sympy(series) == symrs.to_sympy(expected)


def test_limit_positive_infinity() -> None:
    assert math.isinf((1 / x**2).limit(x, 0))
    assert (1 / x**2).limit(x, 0) > 0


def test_compiled_fallback_for_unknown_function() -> None:
    compiled = func("mystery", x).compile(["x"])
    assert compiled.uses_fallback is True
    with pytest.raises((ValueError, TypeError)):
        compiled.eval_f64({"x": 1.0})


def test_compiled_guarded_expression_uses_exact_fallback() -> None:
    compiled = (1 / (1 + x**2)).compile(["x"])
    assert compiled.uses_fallback is True
    assert compiled.eval_f64({"x": 2.0}) == pytest.approx(0.2)


def test_eval_f64_rejects_unknown_symbol() -> None:
    with pytest.raises((ValueError, TypeError)):
        x.eval_f64({"y": 1.0})


def test_sympy_roundtrip_pi_and_e() -> None:
    sympy = pytest.importorskip("sympy")
    assert symrs.to_sympy(symrs.from_sympy(sympy.pi)) == sympy.pi
    assert symrs.to_sympy(symrs.from_sympy(sympy.E)) == sympy.E

def test_compiled_positional_batch_and_rows() -> None:
    expression = (x + y) ** 3 + func("sin", x) * func("cos", y)
    compiled = expression.compile([x, y])
    point = (0.3, -0.7)
    expected = expression.eval_f64({"x": point[0], "y": point[1]})
    assert compiled.eval_point(list(point)) == pytest.approx(expected)
    columns = [[0.0, 0.3, 1.0], [0.0, -0.7, 2.0]]
    expected_batch = [
        expression.eval_f64({"x": first, "y": second})
        for first, second in zip(columns[0], columns[1])
    ]
    assert compiled.eval_batch(columns) == pytest.approx(expected_batch)
    rows = [[first, second] for first, second in zip(columns[0], columns[1])]
    assert compiled.eval_rows(rows) == pytest.approx(expected_batch)
    with pytest.raises((ValueError, TypeError)):
        compiled.eval_point([1.0])
    with pytest.raises((ValueError, TypeError)):
        compiled.eval_batch([[1.0], [2.0], [3.0]])


def test_compiled_horner_and_cse_reduce_operations() -> None:
    expanded = (x + y + z + 1) ** 4
    compiled = expanded.expand().compile([x, y, z])
    counts = compiled.op_counts()
    assert counts["instructions"] == compiled.instruction_count
    assert counts["muls"] < 35  # fewer multiplications than the 35 expanded terms
    assert counts["pows"] == 0
    shared = x + y
    cse_expression = func("sin", shared) ** 2 + func("cos", shared) + func("exp", shared)
    cse_compiled = cse_expression.compile([x, y])
    assert cse_compiled.op_counts()["calls"] == 3
    assert cse_compiled.instruction_count <= 10


def test_compiled_to_c_and_to_rust() -> None:
    compiled = ((x + y + z + 1) ** 4).expand().compile([x, y, z])
    rust = compiled.to_rust("symrs_eval")
    c_source = compiled.to_c("symrs_eval_c")
    assert "pub fn symrs_eval(x0: f64, x1: f64, x2: f64) -> f64 {" in rust
    assert "double symrs_eval_c(double x0, double x1, double x2) {" in c_source
    assert rust.count("*") == compiled.op_counts()["muls"]
    assert c_source.count("*") == compiled.op_counts()["muls"]
    assert rust.count("exp(") == 0
    with pytest.raises((ValueError, TypeError)):
        compiled.to_c("bad name")


def test_compiled_batch_matches_sympy_lambdify() -> None:
    sympy = pytest.importorskip("sympy")
    x_sym, y_sym = sympy.symbols("x y")
    reference = (
        sympy.sin(sympy.exp(x_sym) + y_sym**2)
        + sympy.cos(sympy.log(1 + x_sym**2 + y_sym**2))
        + sympy.exp(-(x_sym**2)) * (1 + y_sym**2)
    )
    compiled = symrs.from_sympy(reference).compile([x, y])
    function = sympy.lambdify((x_sym, y_sym), reference, modules="math")
    points = [(0.1 + 0.05 * index, -0.4 + 0.03 * index) for index in range(16)]
    columns = [[point[0] for point in points], [point[1] for point in points]]
    expected = [float(function(*point)) for point in points]
    assert compiled.eval_batch(columns) == pytest.approx(expected, rel=1e-11, abs=1e-12)


def test_compiled_fallback_batch_methods() -> None:
    compiled = (1 / (1 + x**2)).compile(["x"])
    assert compiled.uses_fallback is True
    assert compiled.eval_point([2.0]) == pytest.approx(0.2)
    assert compiled.eval_batch([[2.0, 0.5]]) == pytest.approx([0.2, 0.8])
    assert compiled.eval_rows([[2.0], [0.5]]) == pytest.approx([0.2, 0.8])
    counts = compiled.op_counts()
    assert counts["instructions"] > 0
    assert counts["muls"] == 0
    with pytest.raises((ValueError, TypeError)):
        compiled.to_rust("fallback")
