"""Behavioural coverage for `Expr.solve` parametric and real-domain solving."""

from __future__ import annotations

import pytest
import symrs
from symrs import Expr, RealRoot, Reals, S, to_sympy

sympy = pytest.importorskip("sympy")


def approximate(value) -> float:
    if isinstance(value, RealRoot):
        return float(value)
    return float(to_sympy(value).evalf(20))


def test_reals_is_an_exported_marker() -> None:
    assert symrs.Reals is Reals


def test_singleton_equations_and_variables_are_accepted() -> None:
    x = S("x")
    expected = [{x: -2}, {x: 2}]
    assert Expr.solve(x**2 - 4, x) == expected
    assert Expr.solve([x**2 - 4], [x]) == expected
    assert Expr.solve(equations=x**2 - 4, vars=x) == expected
    assert Expr.solve(equations=x**2 - 4, variables=x) == expected


def test_conflicting_variable_keywords_are_rejected() -> None:
    x = S("x")
    with pytest.raises(TypeError, match="either vars or variables"):
        Expr.solve(equations=x**2 - 4, vars=x, variables=x)
    with pytest.raises(TypeError, match="requires vars"):
        Expr.solve(equations=x**2 - 4)


def test_underdetermined_linear_system_is_exact_and_parametric() -> None:
    x, y = S("x", "y")
    assert Expr.solve(x + y - 1, [x, y]) == [{x: 1 - y}]
    assert Expr.solve([x + y - 1, 2 * x + 2 * y - 2], [x, y]) == [{x: 1 - y}]


def test_caller_variable_order_is_preserved() -> None:
    x, y, z = S("x", "y", "z")
    solution = Expr.solve(2 * x + y - 1, [y, x])[0]
    sol_x = solution[x]
    assert isinstance(sol_x, Expr) and to_sympy(sol_x) == (1 - sympy.Symbol("y")) / 2
    equations = [x + y + z - 6, y + 2 * z - 5, 3 * x + z - 7]
    assert Expr.solve(equations, [z, x, y]) == [{z: 1, x: 2, y: 3}]


def test_inconsistent_linear_system_has_no_solutions() -> None:
    x, y = S("x", "y")
    assert Expr.solve([x + y - 1, x + y - 2], [x, y]) == []


def test_symbolic_coefficients_remain_exact() -> None:
    a, x = S("a", "x")
    solutions = Expr.solve(a * x - 1, x)
    assert solutions == [{x: 1 / a}]
    sol_x = solutions[0][x]
    assert isinstance(sol_x, Expr) and to_sympy(sol_x) == 1 / sympy.Symbol("a")


def test_generic_quadratic_solutions_are_exact_radicals() -> None:
    x = S("x")
    roots = Expr.solve(x**2 - 2, x)
    assert all(isinstance(row[x], Expr) for row in roots)
    assert [to_sympy(val) for row in roots if isinstance((val := row[x]), Expr)] == [-sympy.sqrt(2), sympy.sqrt(2)]
    complex_roots = Expr.solve(x**2 + 1, x)
    assert all(isinstance(row[x], Expr) for row in complex_roots)
    assert {to_sympy(val) for row in complex_roots if isinstance((val := row[x]), Expr)} == {-sympy.I, sympy.I}


def test_real_domain_filters_complex_univariate_roots() -> None:
    x = S("x")
    assert Expr.solve(x**2 + 1, x, domain=Reals) == []
    roots = Expr.solve(x**2 - 2, x, domain=Reals)
    assert all(isinstance(row[x], Expr) for row in roots)
    assert [to_sympy(val) for row in roots if isinstance((val := row[x]), Expr)] == [-sympy.sqrt(2), sympy.sqrt(2)]
    cubic = Expr.solve(x**3 - 2, x, domain=Reals)
    assert len(cubic) == 1
    assert approximate(cubic[0][x]) == pytest.approx(float(sympy.real_root(2, 3)))
    assert len(Expr.solve(x**3 - 3 * x + 1, x, domain=Reals)) == 3


def test_real_domain_uses_certified_system_solutions() -> None:
    x, y = S("x", "y")
    solutions = Expr.solve([x**2 + y**2 - 3, x * y - 1], [x, y], domain=Reals)
    assert len(solutions) == 4
    for row in solutions:
        assert set(row) == {x, y}
        x_value = approximate(row[x])
        y_value = approximate(row[y])
        assert x_value * x_value + y_value * y_value == pytest.approx(3)
        assert x_value * y_value == pytest.approx(1)


def test_symbolic_radical_real_domain_is_rejected_instead_of_guessed() -> None:
    a, x = S("a", "x")
    with pytest.raises(ValueError, match="unresolved case split"):
        Expr.solve(a * x**2 - 1, x, domain=Reals)


def test_zero_equation_is_unconstrained_and_transcendentals_are_rejected() -> None:
    x = S("x")
    assert Expr.solve(0, x) == [{}]
    with pytest.raises(ValueError, match="use solveset"):
        Expr.solve(symrs.func("sin", x) - 1, x)


def test_unknown_domain_is_rejected() -> None:
    x = S("x")
    with pytest.raises(TypeError, match="domain"):
        Expr.solve(x**2 - 1, x, domain="reals")  # ty: ignore[invalid-argument-type]


def test_existing_solve_polynomial_contract_is_preserved() -> None:
    x = S("x")
    solutions = symrs.solve_polynomial([x**2 - 4], [x])
    assert {to_sympy(row[x]) for row in solutions} == {
        sympy.Integer(-2),
        sympy.Integer(2),
    }
