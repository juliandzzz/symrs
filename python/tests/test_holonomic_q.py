"""Exact coefficient, recurrence, and certificate checks for the holonomic API."""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction

import pytest
from symrs.core import E, Expr
from symrs.holonomic import (
    HolonomicFunction,
    IsolatedReal,
    PRecursiveSequence,
    diagonal,
    q_binomial,
    q_factorial,
    q_gosper,
    q_pochhammer,
    q_zeilberger,
    rational_asymptotic,
    square_root_asymptotic,
)


@pytest.mark.parametrize(
    ("constructor", "expected"),
    [
        (HolonomicFunction.exp, [1, 1, Fraction(1, 2), Fraction(1, 6), Fraction(1, 24)]),
        (HolonomicFunction.sin, [0, 1, 0, Fraction(-1, 6), 0]),
        (HolonomicFunction.cos, [1, 0, Fraction(-1, 2), 0, Fraction(1, 24)]),
        (HolonomicFunction.catalan_ogf, [1, 1, 2, 5, 14]),
        (HolonomicFunction.fibonacci_ogf, [0, 1, 1, 2, 3]),
    ],
)
def test_exact_series_constructors(
    constructor: Callable[[], HolonomicFunction], expected: list[int | Fraction]
) -> None:
    coefficients = constructor().terms(len(expected))
    assert coefficients == expected
    assert all(isinstance(value, Fraction) for value in coefficients)


def test_series_addition_and_cauchy_product() -> None:
    exp = HolonomicFunction.exp()
    sin = HolonomicFunction.sin()
    assert (exp + sin).terms(5) == [1, 2, Fraction(1, 2), 0, Fraction(1, 24)]
    assert (exp * exp).terms(5) == [1, 2, 2, Fraction(4, 3), Fraction(2, 3)]


def test_series_calculus_preserves_exact_constant() -> None:
    sin = HolonomicFunction.sin()
    cos = HolonomicFunction.cos()
    assert sin.differentiate().terms(8) == cos.terms(8)
    assert cos.integrate().terms(8) == sin.terms(8)
    assert cos.integrate(Fraction(3, 2)).terms(6) == [
        Fraction(3, 2),
        1,
        0,
        Fraction(-1, 6),
        0,
        Fraction(1, 120),
    ]


def test_hadamard_product_multiplies_terms_without_convolution() -> None:
    fibonacci = HolonomicFunction.fibonacci_ogf()
    result = fibonacci.hadamard(fibonacci)
    assert result.terms(7) == [0, 1, 1, 4, 9, 25, 64]


def test_extracted_recurrence_annihilates_series_coefficients() -> None:
    series = HolonomicFunction.catalan_ogf()
    recurrence = series.to_recurrence()
    terms = series.terms(9)
    assert recurrence.terms(9) == terms
    assert recurrence.to_holonomic().terms(9) == terms

    index = E("j")
    coefficients = recurrence.shift_coefficients(index)
    assert len(coefficients) >= 2
    assert coefficients[-1] != E(0)
    for n in range(len(terms) - len(coefficients) + 1):
        residual = sum(
            (
                coefficient.subs({index: n}) * term
                for coefficient, term in zip(coefficients, terms[n:])
            ),
            E(0),
        )
        assert residual.as_rational() == 0


def test_explicit_recurrence_uses_exact_seeds_and_symbolic_shifts() -> None:
    sequence = PRecursiveSequence([-1, "m + 1"], iter([Fraction(2, 3)]), variable=E("m"))
    assert sequence.shift_coefficients() == [E(-1), E("n + 1")]
    assert sequence.terms(5) == [
        Fraction(2, 3),
        Fraction(2, 3),
        Fraction(1, 3),
        Fraction(1, 9),
        Fraction(1, 36),
    ]


def test_explicit_recurrence_rejects_inconsistent_initial_values() -> None:
    with pytest.raises(ValueError, match="violate the annihilator"):
        PRecursiveSequence([-1, 1], [1, 2])


def test_rational_diagonal_returns_central_binomial_coefficients() -> None:
    series = diagonal("1 / (1 - u - v)", E("u"), "v")
    assert series.terms(7) == [1, 2, 6, 20, 70, 252, 924]


def test_square_root_diagonal_uses_the_positive_origin_branch() -> None:
    series = diagonal(1, radicand="1 - x - y")
    assert series.terms(4) == [1, Fraction(-1, 4), Fraction(-15, 64), Fraction(-105, 256)]

    with pytest.raises(ValueError, match="regular branch"):
        diagonal(1, radicand="2 - x - y")


def test_multivariate_diagonal_and_certificate_agree() -> None:
    f = "1 / (1 - x - y - z)"
    variables = ["x", "y", "z"]
    series = diagonal(f, iter(variables))
    assert series.terms(4) == [1, 6, 90, 1680]
    cert = diagonal(f, variables=variables, certificate=True)
    assert cert.verify()
    assert cert.function.terms(4) == series.terms(4)


def test_diagonal_rejects_mixed_forms() -> None:
    with pytest.raises(TypeError, match="non-certified diagonal"):
        diagonal(1, radicand="1 - x - y", certificate=True)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="either x and y"):
        diagonal(1, "u", "v", variables=["x", "y"])


def test_rational_asymptotic_certifies_a_double_pole() -> None:
    asymptotic = rational_asymptotic("1 / (1 - 3*x)^2")
    assert asymptotic.exponent == Fraction(1)
    assert not asymptotic.has_inverse_sqrt_pi
    assert_isolated_rational(asymptotic.singularity, Fraction(1, 3))
    assert_isolated_rational(asymptotic.algebraic_factor, Fraction(1))


def test_square_root_asymptotic_certifies_catalan_transfer() -> None:
    asymptotic = square_root_asymptotic(1, -1, "1 - 4*x", "2*x")
    assert asymptotic.exponent == Fraction(-3, 2)
    assert asymptotic.has_inverse_sqrt_pi
    assert_isolated_rational(asymptotic.singularity, Fraction(1, 4))
    assert_isolated_rational(asymptotic.algebraic_factor, Fraction(1))


def assert_isolated_rational(root: IsolatedReal, value: Fraction) -> None:
    lower, upper = root.interval
    assert isinstance(lower, Fraction) and isinstance(upper, Fraction)
    assert lower < value < upper
    (symbol,) = root.defining_polynomial.free_symbols()
    assert root.defining_polynomial.subs({symbol: value}).as_rational() == 0


def test_exact_q_products_and_gaussian_pascal_identity() -> None:
    q = E("q")
    a = Fraction(1, 2)
    assert_rational_equal(q_pochhammer(a, q, 3), (1 - a) * (1 - a * q) * (1 - a * q**2))
    assert q_factorial(5).subs({q: 1}).as_rational() == 120
    assert_rational_equal(q_binomial(5, 2), q_binomial(4, 2) + q**3 * q_binomial(4, 1))
    assert q_binomial(3, 4).as_rational() == 0


def test_q_gosper_returns_the_exact_resonant_laurent_multiplier() -> None:
    q, k = E("q"), E("K")
    ratio = q * (1 + k)
    certificate = q_gosper(ratio)
    assert certificate is not None
    assert certificate.verify()
    multiplier = certificate.multiplier
    assert_rational_equal(multiplier, 1 / k)
    assert_rational_equal(ratio * multiplier.subs({k: q * k}) - multiplier, E(1))


def test_q_gosper_distinguishes_nonexistence_from_invalid_input() -> None:
    assert q_gosper(1) is None
    with pytest.raises(ValueError, match="must be distinct"):
        q_gosper(1, q="K", k="K")
    with pytest.raises(TypeError):
        q_gosper(0.5)  # ty: ignore[invalid-argument-type]  # Deliberately test the untyped Python boundary.


def test_q_zeilberger_certifies_the_terminating_q_chu_vandermonde_identity() -> None:
    q, n, k = E("q"), E("N"), E("K")
    n_ratio = (q * n - 1) / (q * n - k)
    k_ratio = q * (1 - k / n) * (1 - 2 * k) / ((1 - 3 * k) * (1 - q * k))

    certificate = q_zeilberger(n_ratio, k_ratio)
    assert certificate.verify()
    c0, c1 = certificate.coefficients
    assert_rational_equal(c0, -(2 - 3 * n) / (1 - 3 * n))
    assert_rational_equal(c1, E(1))
    multiplier = certificate.multiplier
    assert_rational_equal(
        c0 + c1 * n_ratio,
        k_ratio * multiplier.subs({k: q * k}) - multiplier,
    )


def assert_rational_equal(actual: Expr, expected: Expr) -> None:
    assert actual.to_rational_polynomial() == expected.to_rational_polynomial()
