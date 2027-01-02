"""Scalar Picard-Fuchs equations over algebraic constant fields."""

from fractions import Fraction
from math import factorial

import pytest
from symrs import S, hep, sqrt


@pytest.mark.parametrize("order", [16, 64, 256])
def test_algebraic_oscillator_exact_branches(order: int) -> None:
    u = S("u")
    a = sqrt(3)
    op = hep.PicardFuchsOperator(u, [a, 0, 1])
    assert op.coefficients == (a, 0, 1)
    assert hep.PicardFuchsOperator(u, op.coefficients) == op
    assert op.singular_points() == []
    assert op.indicial_polynomial(0) == [0, -1, 1]
    assert "3" in op._repr_latex_()

    basis = op.frobenius(0, order)
    assert [s.exponent for s in basis.solutions] == [0, 1]
    for r, branch in enumerate(basis.solutions):
        coefficients = branch.coefficients
        assert len(coefficients) == order + 1
        assert coefficients[2] == -a / factorial(2 + r)
        assert coefficients[order] == Fraction(3 ** (order // 4), factorial(order + r))
        assert all(c == 0 for c in coefficients[1::2])


def test_singular_points_exclude_removable_holes_and_conjugates() -> None:
    u = S("u")
    a = sqrt(3)
    op = hep.PicardFuchsOperator(u, [1 / (u - a), 1])
    assert op.singular_points() == [a]
    assert op.indicial_polynomial(a) == [1, 1]
    assert op.indicial_polynomial(-a) == [0, 1]
    assert op.indicial_polynomial(None) == [-1, 1]
    assert op.frobenius(a, 5).first.coefficients == [1, 0, 0, 0, 0, 0]
    assert op.frobenius(None, 3).first.coefficients == [1, a, 3, 3 * a]
    scaled = hep.PicardFuchsOperator(u, [(u + a) ** 2, (u - a) * (u + a) ** 2])
    assert scaled.singular_points() == [a]


def test_algebraic_indicial_polynomial_does_not_invent_rational_exponents() -> None:
    u = S("u")
    op = hep.PicardFuchsOperator(u, [sqrt(3), u])
    assert op.indicial_polynomial(0) == [sqrt(3), 1]
    with pytest.raises(ValueError, match="outside the rationals"):
        op.frobenius(0, 4)
    with pytest.raises(ValueError, match="leading derivative"):
        hep.PicardFuchsOperator(u, [1, sqrt(12) - 2 * sqrt(3)])
    with pytest.raises(ValueError):
        hep.PicardFuchsOperator(u, [sqrt(u), 1])


def test_logarithms_and_nome_retain_algebraic_coefficients() -> None:
    u = S("u")
    a = sqrt(3)
    basis = hep.PicardFuchsOperator(u, [-a, 1, u]).frobenius(0, 4)
    assert basis.second.log_coefficients == [basis.first.coefficients]
    assert basis.first.coefficients[:3] == [1, a, Fraction(3, 4)]
    assert basis.second.coefficients[:3] == [0, -2 * a, Fraction(-9, 4)]
    assert basis.nome(1)[2] == -2 * a


def test_source_and_initial_value_can_extend_the_field() -> None:
    u = S("u")
    a = sqrt(3)
    op = hep.PicardFuchsOperator(u, [0, 1])
    series = op.analytic_solution(0, a + 2 * u, -a, 5)
    assert series.coefficients == [-a, a, 1, 0, 0, 0]


def test_paired_elliptic_factor_in_original_coordinate() -> None:
    u = S("u")
    a = sqrt(3)
    v = u / a
    d = (3 * v**2 - 1) * (4 * v**2 - 3) * (9 * v**2 - 8) * (v + 1)
    p = 6 * v / (3 * v**2 - 1) + 8 * v / (4 * v**2 - 3) + 9 * v / (9 * v**2 - 8) - 1 / (v + 1)
    q = (864 * v**5 + 1296 * v**4 - 513 * v**3 - 1191 * v**2 - 105 * v + 153) / (4 * d)
    op = hep.PicardFuchsOperator(u, [q / 3, p / a, 1])
    poles = op.singular_points()
    assert len(poles) == 7 and -a in poles and a not in poles
    for center, exponents, logs in [
        (1, [0, 0], True),
        (sqrt(Fraction(8, 3)), [0, Fraction(1, 2)], False),
        (-a, [0, 2], False),
        (a, [0, 1], False),
        (None, [1, 2], False),
    ]:
        basis = op.frobenius(center, 5)
        assert [branch.exponent for branch in basis.solutions] == exponents
        assert basis.is_logarithmic is logs
    for order in (8, 24, 48):
        terms = op.frobenius(0, order).first.coefficients
        assert len(terms) == order + 1
        assert terms[:3] == [1, 0, Fraction(17, 64)]
        assert terms[-1] != 0
