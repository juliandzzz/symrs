"""Unit-normalized matrix germs and matching at exact non-dyadic poles."""

from fractions import Fraction

import pytest
from symrs import Q, S, hep
from symrs.numerics import RealBall


def test_rational_pole_and_exact_decimal_destination() -> None:
    x, eps = S("x", "eps")
    system = hep.DifferentialEquationSystem.from_matrix(
        x, eps, [[0, 2**64 + eps / (x - Fraction(1, 36))], [0, 0]]
    )
    ev = hep.MpIntegralEvaluator(system, 96, hep.EvaluationOptions(epsilon_order=1))
    delta = Fraction(1, 10) - Fraction(1, 36)
    for start in ("1/36", Fraction(1, 36), Q(1, 36), ("1/36", 0)):
        frame = ev.evaluate_frobenius_matrix(start, "1e-1")
        # Amplify any rounding of either coordinate beyond an output ulp.
        assert frame[0][0][1].contains(2**64 * delta)
        assert frame[0][0][1].real.width < Fraction(1, 2**86)
        assert frame[1][0][1].real.encloses(RealBall(delta, precision=160).ln())


def test_complex_rational_origins_and_destinations() -> None:
    x, eps = S("x", "eps")
    p = (3 * x - 1) ** 2 * 25 + 9
    system = hep.DifferentialEquationSystem.from_matrix(x, eps, [[(450 * x - 150) / p]])
    ev = hep.MpIntegralEvaluator(system, 128, hep.EvaluationOptions(epsilon_order=0))
    # For A = p'/p, Phi_c(x) = p(x)/p'(c).
    for sign in (-1, 1):
        pole = (Fraction(1, 3), f"{sign}/5")
        target = ("10/21", Fraction(sign, 5))
        value = ev.evaluate_frobenius_matrix(pole, target)[0][0][0]
        assert value.contains(Fraction(1, 7), Fraction(-5 * sign, 98))
        assert value.imaginary.width < Fraction(1, 2**100)


def test_connection_to_one_over_36_without_chart_rescaling() -> None:
    x, eps = S("x", "eps")
    pole = Fraction(1, 36)
    system = hep.DifferentialEquationSystem.from_matrix(x, eps, [[eps / x + eps / (x - pole)]])
    ev = hep.MpIntegralEvaluator(system, 192, hep.EvaluationOptions(series_order=96, epsilon_order=2))
    lower = ev.connection_matrix("0", "1/36", ("0.01", "-0.01"))
    upper = ev.connection_matrix(0, pole, (Fraction(1, 100), "1/100"))
    # The connection on the lower ray is exp(i*pi*eps).
    assert lower[0][0][0].contains(1)
    assert lower[1][0][0].real.contains(0)
    assert lower[1][0][0].imaginary.lower > 3
    assert lower[2][0][0].real.upper < -4
    assert len(lower) == len(upper) == 3
    for row_a, row_b in zip(lower, upper):
        assert row_a[0][0].conjugate().overlaps(row_b[0][0])
        assert row_a[0][0].imaginary.width < Fraction(1, 2**155)


def test_nearby_decimal_is_not_an_exact_pole() -> None:
    x, eps = S("x", "eps")
    system = hep.DifferentialEquationSystem.from_matrix(x, eps, [[1 / (36 * x - 1)]])
    ev = hep.MpIntegralEvaluator(system, 96)
    with pytest.raises(ValueError, match="pole"):
        ev.evaluate_frobenius_matrix("0.02777777777777777777777778", "1")
    with pytest.raises(ValueError, match="exact pole"):
        ev.evaluate_frobenius_matrix(Fraction(1, 36) + Fraction(1, 2**145), "1")
    with pytest.raises(ValueError):
        ev.evaluate_frobenius_matrix(Fraction(1, 36) + Fraction(1, 2**190), "1")
    with pytest.raises(ValueError, match="nonzero denominator"):
        ev.evaluate_frobenius_matrix("1/0", "1")


@pytest.mark.parametrize("invalid", [1 / 36])
def test_inexact_float_is_not_a_pole_coordinate(invalid) -> None:
    x, eps = S("x", "eps")
    system = hep.DifferentialEquationSystem.from_matrix(x, eps, [[1 / (36 * x - 1)]])
    ev = hep.MpIntegralEvaluator(system, 96)
    with pytest.raises(TypeError, match="float"):
        ev.evaluate_frobenius_matrix(invalid, "1")
