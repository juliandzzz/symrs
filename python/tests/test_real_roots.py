"""Differential tests for certified real root isolation and real systems."""

from fractions import Fraction

import pytest
from symrs import Float, RealRoot, from_sympy, real_roots, solve_real_system
from symrs import S as symbol

sympy = pytest.importorskip("sympy")


def assert_contains(root, value):
    lower, upper = root.interval
    assert isinstance(lower, Fraction)
    assert isinstance(upper, Fraction)
    assert sympy.Rational(*lower.as_integer_ratio()) < value
    assert value < sympy.Rational(*upper.as_integer_ratio())


def test_repeated_roots_have_exact_intervals_and_multiplicities():
    x = sympy.Symbol("x")
    polynomial = (x**2 - 2) ** 3 * (3 * x - 1) ** 2 * x * (x**2 + 1)
    expected = sympy.Poly(polynomial, x).real_roots(multiple=False)
    roots = real_roots(from_sympy(polynomial).to_polynomial(), symbol("x"))

    assert len(roots) == len(expected)
    for root, (value, multiplicity) in zip(roots, expected):
        assert isinstance(root, RealRoot)
        assert root.multiplicity == multiplicity
        assert_contains(root, value)
        assert float(root) == pytest.approx(float(value), abs=1e-16)
    assert float(roots[1].approx()) == 0.0


def test_nearby_roots_have_disjoint_intervals_and_distinct_approximations():
    x = sympy.Symbol("x")
    scale = 10**25
    polynomial = (x - 1) * (scale * (x - 1) - 1) ** 2
    expected = sympy.Poly(polynomial, x).real_roots(multiple=False)
    roots = real_roots(from_sympy(polynomial), "x")

    assert len(roots) == 2
    assert roots[0].interval[1] <= roots[1].interval[0]
    assert float(roots[0]) == float(roots[1])
    approximations = []
    for root, (value, multiplicity) in zip(roots, expected):
        assert_contains(root, value)
        assert root.multiplicity == multiplicity
        approximation = root.approx(digits=70)
        assert isinstance(approximation, Float)
        assert approximation.decimal_digits == 70
        exact_approximation = sympy.Rational(*approximation.as_rational())
        assert abs(exact_approximation - value) < sympy.Rational(1, 10**70)
        approximations.append(exact_approximation)
    assert approximations[0] < approximations[1]


def test_approximation_keeps_precision_beyond_binary64_and_at_small_scale():
    x = sympy.Symbol("x")
    scale = 10**40
    polynomial = (scale * x) ** 2 - 2
    _, root = real_roots(from_sympy(polynomial), "x")
    expected = sympy.Poly(polynomial, x).real_roots()[1]

    approximation = root.approx(80)
    assert float(approximation) == pytest.approx(float(expected), rel=1e-15, abs=0)
    rendered = sympy.Rational(approximation.decimal(125))
    exact_approximation = sympy.Rational(*approximation.as_rational())
    tolerance = sympy.Rational(1, scale * 10**80)
    expected_reference = sympy.Rational(expected.evalf(120))
    assert abs(rendered - expected_reference) < tolerance
    assert abs(exact_approximation - expected_reference) < tolerance


def test_coupled_system_coordinates_match_sympy_in_declared_order():
    x, y = sympy.symbols("x y")
    polynomials = [x**2 + y**2 - 3, x * y - 1]
    expected = sorted(sympy.solve_poly_system(polynomials, y, x), key=lambda row: tuple(map(float, row)))
    solutions = solve_real_system(map(from_sympy, polynomials), [symbol("y"), "x"])

    assert len(solutions) == len(expected) == 4
    for row, values in zip(sorted(solutions, key=lambda row: tuple(map(float, row))), expected):
        assert isinstance(row, tuple)
        assert len(row) == len(values)
        for coordinate, value in zip(row, values):
            assert coordinate.multiplicity is None
            assert_contains(coordinate, value)
            assert float(coordinate.approx()) == pytest.approx(float(value))


def test_triangular_solver_is_explicit_for_nonradical_ideals():
    x, y = sympy.symbols("x y")
    polynomials = [x - y + 1, (y**2 - 2) ** 2]
    expected = sympy.solve_poly_system(polynomials, x, y)
    generators = [from_sympy(p).to_polynomial() for p in polynomials]

    with pytest.raises(ValueError, match="nonradical"):
        solve_real_system(generators, ["x", "y"], method="rur")
    auto_solutions = solve_real_system(generators, ["x", "y"])
    solutions = solve_real_system(generators, ["x", "y"], method="triangular")
    assert len(auto_solutions) == len(solutions) == len(expected) == 2
    assert sorted(tuple(round(float(v), 12) for v in row) for row in solutions) == sorted(
        tuple(round(float(v), 12) for v in row) for row in expected
    )


def test_invalid_and_empty_root_problems_are_distinguished():
    x, y = symbol("x"), symbol("y")

    assert real_roots(Fraction(3, 5), x) == []
    assert real_roots(x**2 + 1, x) == []
    assert solve_real_system([x**2 + 1], [x]) == []
    with pytest.raises(ValueError, match="infinitely many real roots"):
        real_roots(0, x)
    with pytest.raises(ValueError, match="undeclared variable y"):
        real_roots(x + y, x)
    with pytest.raises(ValueError, match="degree limit"):
        real_roots((x + 1) ** (10**6), x)
    with pytest.raises(ValueError, match="not zero-dimensional"):
        solve_real_system([x + y], [x, y])
    with pytest.raises(ValueError, match="declared more than once"):
        solve_real_system([x], [x, x])
    with pytest.raises(ValueError, match="digits"):
        real_roots(x, x)[0].approx(0)
