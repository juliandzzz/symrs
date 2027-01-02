"""Certified Riemann zeta in exact expressions and on interval inputs."""

from fractions import Fraction
from math import comb

import pytest
from symrs import ComplexBall, RealBall, S, evaluate_ball, pi, zeta


@pytest.mark.parametrize("bits", [132, 256, 512])
def test_zeta_three_encloses_consecutive_apery_sums(bits):
    value = evaluate_ball(zeta(3), precision=bits)
    # At 132 bits this is the 79/80 pair used for the kite connection.
    n = bits // 2 + 14
    partial = sum(Fraction(5 * (-1) ** (k - 1), 2 * k**3 * comb(2 * k, k)) for k in range(1, n))
    following = partial + Fraction(5 * (-1) ** (n - 1), 2 * n**3 * comb(2 * n, n))

    assert value.precision == bits
    assert value.width < Fraction(1, 1 << (bits - 8))
    assert value.contains(partial) and value.contains(following)


def test_ball_zeta_integer_values_without_symbolic_normalization():
    s = S("s")
    expression = S("zeta")(s)
    for order, expected in [(0, Fraction(-1, 2)), (-1, Fraction(-1, 12)), (-2, 0)]:
        assert evaluate_ball(expression, {s: RealBall(order)}) == RealBall(expected)
    for order, denominator in [(2, 6), (4, 90)]:
        reference = evaluate_ball(pi**order / denominator, precision=192)
        assert evaluate_ball(expression, {s: RealBall(order)}).encloses(reference)


def test_ball_zeta_nonintegral_orders_and_real_intervals():
    p = 96
    left = RealBall(Fraction(-1, 2), precision=p).zeta()
    right = evaluate_ball("zeta(3/2)", precision=p)
    # Functional equation: zeta(-1/2) = -zeta(3/2)/(4*pi).
    assert left.overlaps(-right / evaluate_ball(4 * pi, precision=p))
    assert left.width < Fraction(1, 1 << (p - 8))
    critical = evaluate_ball("zeta(1/2)", precision=p)
    assert critical.contains(Fraction("-1.460354508809586812889499152515298"))
    assert RealBall.from_bounds(2, 4).zeta().encloses(evaluate_ball(zeta(3)))
    assert RealBall.from_bounds(-4, -2).zeta().contains(Fraction(1, 120))


def test_ball_zeta_pole_is_not_rounded_onto_nearby_arguments():
    p = 132
    displacement = Fraction(1, 1 << 150)
    for delta in [displacement, -displacement]:
        value = RealBall(1 + delta, precision=p).zeta()
        assert value.width < Fraction(1, 1 << (p - 8))
        assert Fraction("0.57721") < value.lower - 1 / delta < Fraction("0.57722")
    for domain in [RealBall(1), RealBall.from_bounds(0, 1), RealBall.from_bounds(0, 2)]:
        with pytest.raises(ValueError, match="pole"):
            domain.zeta()
    with pytest.raises(ValueError, match="pole"):
        evaluate_ball("zeta(1)")


def test_complex_ball_zeta_preserves_real_axis_and_conjugation():
    assert ComplexBall.from_exact(3).zeta() == ComplexBall(evaluate_ball(zeta(3)))
    point = ComplexBall.from_exact(1, 1, precision=80)
    value = point.zeta()
    assert value.conjugate().overlaps(point.conjugate().zeta())
    assert value.real.width + value.imaginary.width < Fraction(1, 1 << 70)
    with pytest.raises(ValueError, match="pole"):
        ComplexBall(RealBall(1), RealBall(0, 1)).zeta()
