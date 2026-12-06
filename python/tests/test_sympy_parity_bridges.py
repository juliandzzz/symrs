"""Python API tests for definite integration, root finding, and exact solvers."""

from fractions import Fraction
from itertools import repeat

import pytest
from symrs import (
    Expr,
    S,
    cos,
    definite_integrate,
    from_sympy,
    nsolve,
    solve_linear_program,
    solve_rational_inequality,
    to_sympy,
)


def test_definite_integrate_matches_sympy_on_rational_bounds():
    sympy = pytest.importorskip("sympy")
    x = sympy.Symbol("x")
    integrand = x**4 + x / 3 - 1
    lower, upper = Fraction(-1, 3), Fraction(2, 5)

    result = definite_integrate(from_sympy(integrand), "x", lower, upper)

    expected = sympy.integrate(
        integrand, (x, sympy.Rational(lower), sympy.Rational(upper))
    )
    assert isinstance(result, Expr)
    assert to_sympy(result) == expected


def test_definite_integrate_reports_poles_and_invalid_bounds():
    x = S("x")

    with pytest.raises(ValueError, match="interior pole"):
        definite_integrate(1 / x, x, -1, 1)
    with pytest.raises(ValueError, match="strictly increasing"):
        definite_integrate(x, x, 1, 0)
    with pytest.raises(TypeError, match="Fraction"):
        definite_integrate(x, x, 0.1, 1)


def test_nsolve_matches_sympy_for_transcendental_equation():
    sympy = pytest.importorskip("sympy")
    x = S("x")
    sx = sympy.Symbol("x")

    root = nsolve(cos(x) - x, x, 0.5)

    assert root == pytest.approx(
        float(sympy.nsolve(sympy.cos(sx) - sx, sx, 0.5)), abs=1e-12
    )


def test_nsolve_honors_iteration_cap_and_tolerance():
    x = S("x")

    assert nsolve(x - 2, x, 0.0, max_iter=1) == 2.0
    assert nsolve(x**2 - 2, x, 1.0, tol=1e-2, max_iter=2) == pytest.approx(17 / 12)
    with pytest.raises(ValueError, match="did not converge after 2 updates"):
        nsolve(x**2 - 2, x, 1.0, tol=1e-12, max_iter=2)


def test_nsolve_preserves_roots_of_small_scaled_equations():
    x = S("x")
    expression = Fraction(1, 10**20) * (x - 2)

    assert nsolve(expression, x, 1.0, max_iter=1) == 2.0


def test_nsolve_reports_zero_derivative_and_source_domain_error():
    x = S("x")

    with pytest.raises(ValueError, match="zero derivative"):
        nsolve(x**2 - 2, x, 0.0)
    with pytest.raises(ValueError, match="domain condition is false"):
        nsolve((x - 1) / (x - 1) - 1, x, 1.0)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"x0": float("inf")}, "x0 must be finite"),
        ({"tol": float("nan")}, "tol must be positive and finite"),
        ({"tol": 0}, "tol must be positive and finite"),
        ({"max_iter": 0}, "max_iter must be between"),
    ],
)
def test_nsolve_rejects_invalid_numeric_controls(kwargs, error):
    x = S("x")
    options = {"x0": 0.5, **kwargs}

    with pytest.raises(ValueError, match=error):
        nsolve(x, x, **options)


def test_rational_inequality_uses_denominator_sign_and_excludes_pole():
    x = S("x")

    intervals, points = solve_rational_inequality((x - 1) / (x + 1), x, ">=")

    assert len(intervals) == 2
    assert intervals[0][0] is None
    assert float(intervals[0][1]) == -1.0
    assert float(intervals[1][0]) == 1.0
    assert intervals[1][1] is None
    assert [float(point) for point in points] == [1.0]


def test_rational_inequality_preserves_canceled_holes():
    x = S("x")

    intervals, points = solve_rational_inequality((x - 1) / (x - 1), x)

    assert len(intervals) == 2
    assert intervals[0][0] is None
    assert float(intervals[0][1]) == float(intervals[1][0]) == 1.0
    assert intervals[1][1] is None
    assert points == []


def test_rational_inequality_points_keep_exact_irrational_isolators():
    x = S("x")

    intervals, points = solve_rational_inequality(x**2 - 2, x, "==")

    assert intervals == []
    assert len(points) == 2
    assert points[0].interval[1] < 0 < points[1].interval[0]
    lower, upper = points[1].interval
    assert isinstance(lower, Fraction)
    assert lower**2 < 2 < upper**2


def test_rational_inequality_rejects_invalid_relation_variable_and_degree():
    x, y = S("x"), S("y")

    with pytest.raises(ValueError, match="op must be"):
        solve_rational_inequality(x, x, "=>")
    with pytest.raises(ValueError, match="undeclared variable y"):
        solve_rational_inequality(x + y, x)
    with pytest.raises(OverflowError, match="degree limit"):
        solve_rational_inequality((x + 1) ** (10**12), x)


def test_linear_program_returns_exact_primal_and_dual_optimum():
    result = solve_linear_program([[1, 1]], [Fraction(2, 3)], [1, 2])

    assert result == {
        "status": "optimal",
        "primal": [Fraction(0), Fraction(2, 3)],
        "objective_value": Fraction(4, 3),
        "dual_multipliers": [Fraction(2)],
        "objective_upper_bound": Fraction(4, 3),
    }
    assert isinstance(result["objective_value"], Fraction)


def test_linear_program_returns_farkas_certificate_for_infeasibility():
    result = solve_linear_program([[1], [1]], [0, 1], [1])

    assert result["status"] == "infeasible"
    first, second = result["multipliers"]
    assert first + second >= 0
    assert second < 0


def test_linear_program_returns_improving_ray_for_unboundedness():
    result = solve_linear_program([[1, -1]], [0], [1, 1])

    assert result["status"] == "unbounded"
    x, y = result["feasible_point"]
    dx, dy = result["improving_ray"]
    assert x == y >= 0
    assert dx == dy > 0
    assert result["initial_objective"] == x + y
    assert result["objective_improvement"] == dx + dy


def test_linear_program_rejects_malformed_and_unbounded_input_iterables():
    with pytest.raises(ValueError, match="row 0 has 2 coefficients; expected 1"):
        solve_linear_program([[1, 2]], [1], [1])
    with pytest.raises(TypeError, match="Fraction"):
        solve_linear_program([[0.5]], [1], [1])
    with pytest.raises(OverflowError, match="constraint limit"):
        solve_linear_program(repeat([1]), [], [1])
