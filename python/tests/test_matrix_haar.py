"""Exact Haar frame moments and Gaussian matrix Stein identities."""

from fractions import Fraction

import pytest
from symrs import E, Q, S, pi, symbols
from symrs.ml import matrix_calc as _mc

gaussian_quarter_circle_efficiency = _mc.gaussian_quarter_circle_efficiency
gaussian_stein_integrand = _mc.gaussian_stein_integrand
haar_hermitian_projector_cross_eigenvalues = _mc.haar_hermitian_projector_cross_eigenvalues
haar_hermitian_projector_sandwich_eigenvalues = _mc.haar_hermitian_projector_sandwich_eigenvalues
haar_hermitian_skew_sylvester_eigenvalues = _mc.haar_hermitian_skew_sylvester_eigenvalues
haar_projector_sandwich_coefficient = _mc.haar_projector_sandwich_coefficient
haar_skew_sylvester_coefficient = _mc.haar_skew_sylvester_coefficient
haar_symmetric_projector_cross_eigenvalues = _mc.haar_symmetric_projector_cross_eigenvalues
haar_symmetric_projector_sandwich_eigenvalues = _mc.haar_symmetric_projector_sandwich_eigenvalues
haar_symmetric_skew_sylvester_eigenvalues = _mc.haar_symmetric_skew_sylvester_eigenvalues
orthogonal_frame_moment = _mc.orthogonal_frame_moment
unitary_frame_moment = _mc.unitary_frame_moment


def test_orthogonal_frame_moments_use_exact_second_and_fourth_order_rules():
    n = S("n")
    assert orthogonal_frame_moment(n, [(0, 0)] * 2).subs(n, 5).as_rational() == Fraction(1, 5)
    repeated = orthogonal_frame_moment(n, [(0, 0)] * 4)
    assert repeated.subs(n, 1).as_rational() == 1
    assert repeated.subs(n, 5).as_rational() == Fraction(3, 35)
    crossed = [(0, 0), (1, 1), (0, 1), (1, 0)]
    assert orthogonal_frame_moment(3, crossed) == Q(-1, 30)


def test_unitary_frame_moments_respect_phase_and_pairing():
    n = S("n")
    left = [(0, 0), (1, 1)]
    right = [(0, 1), (1, 0)]
    assert unitary_frame_moment(n, left[:1], left[:1]).subs(n, 4).as_rational() == Fraction(1, 4)
    assert unitary_frame_moment(n, left, right).subs(n, 4).as_rational() == Fraction(-1, 60)
    assert unitary_frame_moment(4, left, []) == E(0)
    with pytest.raises(ValueError, match="out of bounds"):
        unitary_frame_moment(1, left, [])


def test_projector_sandwich_specializes_the_dimension_free_coefficient():
    m, n, r = symbols("m n r")
    coefficient = haar_projector_sandwich_coefficient(m, n, r)
    assert coefficient.subs({m: 4, n: 5, r: 2}).as_rational() == Fraction(3, 10)
    assert haar_projector_sandwich_coefficient(4, 5, 4) == E(0)
    with pytest.raises(ValueError, match="frame rank"):
        haar_projector_sandwich_coefficient(4, 5, 6)


def test_haar_skew_sylvester_averages_distinct_and_repeated_values():
    assert haar_skew_sylvester_coefficient(4, 5, [1, 2, 4]) == Q(7, 100)
    assert haar_skew_sylvester_coefficient(4, 5, [2, 2, 2]) == Q(3, 40)
    assert haar_skew_sylvester_coefficient(4, 5, [0, 1]) == Q(1, 10)
    with pytest.raises(ValueError, match="positive sum"):
        haar_skew_sylvester_coefficient(4, 5, [0, 0])


def test_gaussian_stein_rewrites_the_weighted_divergence_not_the_pairing():
    x, y = symbols("x y")
    field = [[x**3 + y, x * y]]
    result = gaussian_stein_integrand([[x, y]], field, 2)
    assert result == 2 * (3 * x**2 + x)
    # Under independent N(0, 2), E[2 div Φ] = 2(3·2 + 0) = 12.
    # Independently, E[x Φ₁ + y Φ₂] = E[x⁴ + xy + xy²] = 3·2² = 12.
    with pytest.raises(ValueError, match="distinct symbol"):
        gaussian_stein_integrand([[x, x]], field, 2)


def test_square_gaussian_quarter_circle_efficiency_is_exact():
    assert gaussian_quarter_circle_efficiency() == Q(9, 64) * pi**2


def test_coupled_symmetric_haar_fourth_order_eigenvalue_helpers() -> None:
    m, r = symbols("m r")
    lam_tr, lam_sym0, lam_skew = haar_symmetric_projector_sandwich_eigenvalues(m, r)
    assert lam_tr.equals(1 - r / m)
    assert lam_sym0.equals(
        (1 - r / m) ** 2 + r * (m - r) * (m - 2) / (m**2 * (m - 1) * (m + 2))
    )
    assert lam_skew.equals((m - r) * (m - r - 1) / (m * (m - 1)))

    l1, l2 = symbols("l1 l2", positive=True)
    c_tr, c_sym0, c_skew = haar_symmetric_projector_cross_eigenvalues(m, r, [l1])
    assert c_tr.is_zero()
    assert c_sym0.equals(2 * (m - r) / ((m - 1) * (m + 2) * l1))
    assert c_skew.equals(2 * (m - r) / (m * (m - 1) * l1))

    s_tr, s_sym0, s_skew = haar_symmetric_skew_sylvester_eigenvalues(m, [l1, l2])
    assert s_tr.is_zero() and s_sym0.is_zero()
    assert s_skew.equals(haar_skew_sylvester_coefficient(m, m, [l1, l2], symmetric=True))
    with pytest.raises(ValueError):
        haar_skew_sylvester_coefficient(4, 5, [1, 2], symmetric=True)


def test_coupled_hermitian_haar_unitary_fourth_order_eigenvalue_helpers() -> None:
    m, r = symbols("m r")
    lam_tr, lam_sl = haar_hermitian_projector_sandwich_eigenvalues(m, r)
    assert lam_tr.equals(1 - r / m)
    assert lam_sl.equals((1 - r / m) ** 2 - r * (m - r) / (m**2 * (m**2 - 1)))

    l1, l2 = symbols("l1 l2", positive=True)
    c_tr, c_sl = haar_hermitian_projector_cross_eigenvalues(m, r, [l1])
    assert c_tr.is_zero()
    assert c_sl.equals(2 * (m - r) / ((m**2 - 1) * l1))

    s_tr, s_sl = haar_hermitian_skew_sylvester_eigenvalues(m, [l1, l2])
    assert s_tr.is_zero()
    assert s_sl.equals(4 / ((m**2 - 1) * (l1 + l2)))
    with pytest.raises(ValueError):
        haar_hermitian_projector_sandwich_eigenvalues(1, 0)
