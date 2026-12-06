"""Behavioural tests for the ergonomic `symrs` API."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction

import pytest
import symrs
from symrs import E, Expression, Float, Polynomial, S, polynomial


def equivalent(left: symrs.Expr, right: object) -> bool:
    """True when two expressions agree after SymPy simplification."""
    sympy = pytest.importorskip("sympy")
    if isinstance(right, symrs.Expr):
        right = symrs.to_sympy(right.without_conditions())
    difference = symrs.to_sympy(left.without_conditions()) - sympy.sympify(right)
    return sympy.simplify(difference) == 0


def test_symbol_factory_and_tuple_unpacking() -> None:
    x, y, f = S('x', 'y', 'f')
    assert isinstance(x, symrs.Symbol)
    assert isinstance(x, symrs.Expr)
    assert (x.symbol_name(), y.symbol_name(), f.symbol_name()) == ("x", "y", "f")
    single = S('x')
    assert isinstance(single, symrs.Symbol)
    assert not isinstance(single, tuple)
    assert single == x
    assert S() == ()


def test_callable_symbols_build_function_applications() -> None:
    x, y, f = S('x', 'y', 'f')
    expression = (x + 1) ** 2 + f(y, x) / 3
    assert expression.function_name() is None
    application = f(y, x)
    assert application.function_name() == "f"
    assert application.function_args() == [y, x]
    assert equivalent(expression, "(x + 1)**2 + f(y, x)/3")
    assert symrs.func("f", y, x) == application


def test_parser_accepts_caret_and_double_star() -> None:
    x, y = S('x', 'y')
    caret = E('(x+y)^3 + x*y')
    stars = E('(x+y)**3 + x*y')
    assert caret == stars
    assert equivalent(caret, "(x + y)**3 + x*y")
    assert E(3) == symrs.integer(3)
    assert E(Fraction(3, 4)) == symrs.rational(3, 4)
    assert E(x + 1) == x + 1
    assert E(polynomial("(x+1)^2")) == 1 + 2 * x + x**2
    assert E("1/x + y") == y + 1 / x


def test_collect_groups_by_powers() -> None:
    x = S('x')
    expression = E('(x+y)^3 + x*y').expand()
    collected = expression.collect(x)
    assert equivalent(collected, expression)
    assert collected.expand() == expression
    grouped = E("x^2*y + x*y + x^2 + x + y").collect(x)
    assert equivalent(grouped, "(y + 1)*x**2 + (y + 1)*x + y")
    assert grouped.collect(x) == grouped


def test_replace_symbolic_substitution() -> None:
    x, y = S('x', 'y')
    expression = E('f(x) + x')
    replaced = expression.replace(x, y + 1)
    assert replaced == symrs.func("f", y + 1) + (y + 1)
    assert E("x^2 + y").replace(x, y + 1) == (y + 1) ** 2 + y


def test_replace_wildcard_pattern() -> None:
    x_ = S('x_')
    f = S('f')
    expression = E('f(1) + f(2) + f(3)')
    assert expression.replace(f(x_), x_**2) == 14
    nested = E('f(f(1))')
    assert nested.replace(f(x_), x_ + 1) == 3
    g = S('g')
    x_, y_ = S('x_', 'y_')
    assert E('g(1, 2)').replace(g(x_, y_), x_ * y_ + x_) == 3


def test_derivative_with_order() -> None:
    x = S('x')
    expression = E('(x+1)^3 + sin(x)')
    assert equivalent(expression.derivative(x), "3*(x + 1)**2 + cos(x)")
    assert expression.derivative(x) == expression.diff(x)
    assert E('x^4').derivative(x, 2) == 12 * x**2
    assert expression.derivative(x, 0) == expression


def test_factor_without_variable_argument() -> None:
    x, y = S('x', 'y')
    poly_expression = E('(x+1)^2*(x+y)').expand()
    factored = poly_expression.factor()
    assert factored.expand() == poly_expression
    assert equivalent(factored, "(x + 1)**2*(x + y)")
    assert E('x^2 - y^2').factor() == (x + y) * (x - y)
    assert E('x^2 - 1').factor() == (x - 1) * (x + 1)
    assert E("x^2 - 1").factor(x) == (x - 1) * (x + 1)
    with pytest.raises((ValueError, TypeError)):
        (x * y).factor(x)


def test_integrate_dispatches_to_exact_backends() -> None:
    x = S('x')
    arctan = (1 / (x**2 + 1)).integrate(x)
    assert arctan.function_name() == "ArcTan"
    assert equivalent(arctan, "atan(x)")
    logarithmic = (2 * x / (x**2 + 1)).integrate(x)
    assert equivalent(logarithmic.diff(x), "2*x/(x**2 + 1)")
    native = (x * symrs.log(x)).integrate(x)
    assert equivalent(native.diff(x), "x*log(x)")


def test_integrate_with_steps_returns_overview_and_steps() -> None:
    x = S('x')
    result, overview, steps = (x / (x + 1)).integrate_with_steps(x)
    assert isinstance(result, symrs.Expr)
    assert isinstance(overview, symrs.StepOverview)
    assert isinstance(steps, list) and steps
    assert all(isinstance(step, str) for step in steps)
    assert overview.steps == steps
    assert str(overview)
    assert equivalent(result.diff(x), "x/(x + 1)")
    assert equivalent(result, "x - log(abs(x + 1))")


def test_together_combines_over_common_denominator() -> None:
    combined = E('1/x + (2*x+y+z)/y').together()
    assert equivalent(combined, "1/x + (2*x + y + z)/y")
    assert combined.function_name() is None


def test_apart_partial_fractions() -> None:
    x = S('x')
    decomposed = E('(y+2*x^2+x*y+x*z)/(x*y)').apart(x)
    assert equivalent(decomposed, "(y + 2*x**2 + x*y + x*z)/(x*y)")
    assert equivalent(decomposed, "2*x/y + (y + z)/y + 1/x")
    univariate = E('1/(x^2-1)').apart(x)
    assert equivalent(univariate, "1/(x**2 - 1)")


def test_cancel_removes_common_factors() -> None:
    cancelled = E('1+(y+1)^10*(x+1)/(x^2+2*x+1)').cancel()
    assert equivalent(cancelled, "1 + (y + 1)**10/(x + 1)")
    assert equivalent(E('(x^2-1)/(x-1)').cancel(), 'x + 1')


def test_series_about_arbitrary_point() -> None:
    x = S('x')
    around_zero = E('exp(5+x)/(1-x)').series(x, 0, 3)
    assert equivalent(around_zero, "exp(5)*(1 + 2*x + 5*x**2/2 + 8*x**3/3)")
    around_one = E('exp(x)').series(x, 1, 3)
    assert equivalent(around_one, "exp(1)*(1 + (x - 1) + (x - 1)**2/2 + (x - 1)**3/6)")


def test_series_order_only_is_backwards_compatible() -> None:
    x = S('x')
    series = symrs.func("exp", x).series(x, 4)
    assert series == 1 + x + x**2 / 2 + x**3 / 6 + x**4 / 24
    assert symrs.to_sympy(E("1/(1-x)").series(x, 4).without_conditions()) == symrs.to_sympy(
        1 + x + x**2 + x**3 + x**4
    )


def test_solve_parametric_linear_system() -> None:
    x, y, c, f = S('x', 'y', 'c', 'f')
    solutions = Expression.solve([f(c) * x + y + c, y + c**2], [x, y])
    assert len(solutions) == 1
    solution = solutions[0]
    assert equivalent(solution[x], "(c**2 - c)/f(c)")
    assert solution[y] == -(c**2)


def test_solve_polynomial_system() -> None:
    x, y = S('x', 'y')
    solutions = Expression.solve([x + y - 3, x - y - 1], [x, y])
    assert solutions == [{x: 2, y: 1}]
    quadratic = Expression.solve([x**2 - 4], [x])
    assert {row[x] for row in quadratic} == {symrs.integer(2), symrs.integer(-2)}


def test_float_accepts_multiple_exact_inputs() -> None:
    assert float(Float(1)) == 1.0
    assert float(Float("1.5")) == 1.5
    assert float(Float(Fraction(3, 4))) == 0.75
    assert float(Float(Decimal("0.25"))) == 0.25
    assert Float("1.5") == Float(Fraction(3, 2))
    assert Float(2) + Float(3) == Float(5)
    assert Float(3) / Float(4) == Float(Fraction(3, 4))
    assert -Float(2) == Float(-2)
    assert str(Float(3)) == "3"
    assert "Float" in repr(Float(3))


def test_high_precision_evaluator_matches_decimal_digits() -> None:
    x, y = S('x', 'y')
    evaluator = E('x*y + x^2').evaluator([x, y])
    values = evaluator.evaluate_with_prec([Float(1), Float(2)], 16)
    assert len(values) == 1
    assert float(values[0]) == pytest.approx(3.0, rel=0, abs=1e-16)
    assert Decimal(str(values[0])) == Decimal(3)
    higher = evaluator.evaluate_with_prec([Float("0.1"), Float("0.2")], 30)[0]
    assert float(higher) == pytest.approx(0.03, rel=0, abs=1e-18)
    assert evaluator.variables == ["x", "y"]


def test_polynomial_object_round_trip_and_calculus() -> None:
    x, y = S('x', 'y')
    poly = E('(x+1)^2*(x+y)').expand().to_polynomial(vars=[x, y])
    assert isinstance(poly, Polynomial)
    assert poly.variables == ["x", "y"]
    assert poly.term_count == 6
    assert equivalent(poly.to_expr(), "(x + 1)**2*(x + y)")
    assert equivalent(
        poly.derivative(x).to_expr(), "3*x**2 + 2*x*y + 4*x + 2*y + 1"
    )
    assert equivalent(poly.factor(), "(x + 1)**2*(x + y)")


def test_general_multivariate_factorization_preserves_units_and_multiplicities() -> None:
    x, y, z = S("x", "y", "z")
    linear = x + 3 * y / 2 - z / 2 + Fraction(5, 2)
    factored = 2 * (x + y + 1)**2 * (x**2 - y + 3) * linear
    expanded = factored.expand()
    assert expanded.factor() == factored
    assert expanded.to_polynomial().factor() == factored


def test_polynomial_gcd_and_exact_division() -> None:
    left = E('(x+1)^2*(x+y)').expand().to_polynomial()
    right = E('(x+1)*(x+y)').expand().to_polynomial()
    common = left.gcd(right)
    assert equivalent(common.to_expr(), "(x + 1)*(x + y)")
    assert equivalent(left.div_exact(right).to_expr(), "x + 1")
    assert equivalent(E('x^2-1').gcd(E('(x-1)^2')), 'x - 1')


def test_rich_latex_display() -> None:
    x = S('x')
    expression = E('(x+1)^2/(x-y)')
    rendered = expression._repr_latex_()
    assert rendered.startswith("$") and rendered.endswith("$")
    assert "\\frac" in rendered
    poly = E("(x+1)^2").to_polynomial()
    assert poly._repr_latex_().startswith("$")
    _, overview, _ = (x / (x + 1)).integrate_with_steps(x)
    assert overview._repr_latex_().startswith("$")
    mat_latex = symrs.Matrix([[1, x], [0, 2]])._repr_latex_()
    assert mat_latex.startswith("$") and r"\begin{bmatrix}" in mat_latex
    eq_latex = symrs.Eq(x**2, 4)._repr_latex_()
    assert eq_latex.startswith("$") and "=" in eq_latex
    assert symrs.pi.to_latex() == r"\pi"
    assert symrs.I.to_latex() == "i"
    assert symrs.sqrt(x).to_latex() == r"\sqrt{x}"
    assert (1 / symrs.sqrt(x)).to_latex() == r"\frac{1}{\sqrt{x}}"
    assert symrs.abs(x).to_latex() == r"\left|x\right|"
    assert symrs.sin(symrs.abc.theta).to_latex() == r"\sin\left(\theta\right)"
    assert symrs.abc.lamda.to_latex() == r"\lambda"
    assert str(symrs.Matrix([[1, 2], [3, 4]])) == "Matrix([[1, 2], [3, 4]])"
    assert str(symrs.Eq(x**2, 4)) == "x^2 == 4"


def test_convenience_transcendental_helpers() -> None:
    x = S('x')
    assert symrs.sin(x) == symrs.func("sin", x)
    assert symrs.cos(x) == symrs.func("cos", x)
    assert symrs.tan(x) == symrs.func("tan", x)
    assert symrs.exp(x) == symrs.func("exp", x)
    assert symrs.log(x) == symrs.func("log", x)
    assert symrs.atan(x) == symrs.func("ArcTan", x)
    assert symrs.asin(x) == symrs.func("ArcSin", x)
    assert symrs.acos(x) == symrs.func("ArcCos", x)
    assert symrs.sinh(x) == symrs.func("sinh", x)
    assert symrs.cosh(x) == symrs.func("cosh", x)
    assert symrs.tanh(x) == symrs.func("tanh", x)
    assert symrs.sqrt(x) == symrs.pow_rational(x, 1, 2)


def test_expression_alias_and_version() -> None:
    assert Expression is symrs.Expr
    assert isinstance(symrs.__version__, str)