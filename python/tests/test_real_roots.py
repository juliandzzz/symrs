"""Differential tests for certified real root isolation and real systems."""

from fractions import Fraction

import pytest
from symrs import Float, RealRoot, from_sympy, real_roots, solve_real_system
from symrs import S as symbol
from symrs.real_geometry import sturm_habicht_count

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
        exact_approximation = sympy.Rational(approximation.numerator, approximation.denominator)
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
    exact_approximation = sympy.Rational(approximation.numerator, approximation.denominator)
    tolerance = sympy.Rational(1, scale * 10**80)
    expected_reference = sympy.Rational(expected.evalf(120))
    assert abs(rendered - expected_reference) < tolerance
    assert abs(exact_approximation - expected_reference) < tolerance


@pytest.mark.parametrize("degree", [8, 16, 32])
def test_repeated_float_probes_of_signed_high_degree_roots(degree):
    x = symbol("x")
    roots = real_roots((3 * x**degree - 2).to_polynomial([x]), x)
    assert len(roots) == 2
    for root, sign in zip(roots, (-1, 1)):
        initial = root.interval
        expected = sign * (2 / 3) ** (1 / degree)
        assert float(root) == pytest.approx(expected, rel=2e-16)
        assert float(root.approx(32)) == float(root)
        assert root.interval == initial


@pytest.mark.parametrize("degree", [12, 22, 24])
def test_dense_rational_isolation_and_multiplicity_share_strict_brackets(degree):
    x = symbol("x")
    # Dense coefficients with unrelated denominators stress remainder growth.
    q = sum(Fraction(10**36 + i**11, 101 + i**3) * x**i for i in range(degree // 2))
    polynomial = (x**2 - 2) * (q**2 + 1)
    assert sturm_habicht_count(polynomial, x) == 2
    assert sturm_habicht_count(polynomial, x, lower=0) == 1
    for source in (polynomial, polynomial.to_polynomial([x])):
        left, right = real_roots(source, x)
        assert left.interval[1] <= right.interval[0]
        for sign, root in ((-1, left), (1, right)):
            lo, hi = root.interval
            assert root.multiplicity == 1
            assert (lo**2 - 2) * (hi**2 - 2) < 0
            value = root.approx(70).as_rational()
            assert lo < value < hi and value * sign > 0
            assert abs(value**2 - 2) < Fraction(1, 10**68)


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
    with pytest.raises(ValueError, match="not zero-dimensional"):
        solve_real_system([x + y], [x, y])
    with pytest.raises(ValueError, match="declared more than once"):
        solve_real_system([x], [x, x])
    with pytest.raises(ValueError, match="digits"):
        real_roots(x, x)[0].approx(0)
