"""Differential tests and independent checks of summation certificates."""

from fractions import Fraction

import pytest
import symrs as sr

sp = pytest.importorskip("sympy")


def test_gosper_shift_quotient_certificate():
    k = sr.Symbol("k")
    certificate = sr.gosper_sum(k / (k + 2), k)
    assert isinstance(certificate, sr.GosperCertificate)
    assert certificate.variable == k
    assert certificate.antidifference is None
    assert certificate.verify()
    sk = sp.Symbol("k")
    ratio = sr.to_sympy(certificate.shift_quotient)
    multiplier = sr.to_sympy(certificate.multiplier)
    assert sp.cancel(ratio * multiplier.subs(sk, sk + 1) - multiplier) == 1
    with pytest.raises(AttributeError):
        certificate.multiplier = sr.Expr(0)  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize("q", [1, Fraction(3, 2)])
def test_gosper_term_certificate(q):
    k = sr.Symbol("k")
    term = k**2 + 1
    if q != 1:
        term *= sr.Expr(q) ** k
    certificate = sr.gosper_sum(term, k, term=True)
    assert certificate is not None and certificate.verify()
    sk = sp.Symbol("k")
    assert certificate.antidifference is not None
    antidifference = sr.to_sympy(certificate.antidifference)
    oracle = (sk**2 + 1) * sp.Rational(q) ** sk
    assert sp.simplify(antidifference.subs(sk, sk + 1) - antidifference - oracle) == 0


def test_gosper_proven_absence_is_not_invalid_or_unsupported():
    k = sr.Symbol("k")
    assert sr.gosper_sum(k / (k + 1), k) is None
    assert sr.gosper_sum(1 / k, k, term=True) is None
    with pytest.raises(ValueError, match="zero"):
        sr.gosper_sum(0, k)
    with pytest.raises(NotImplementedError):
        sr.gosper_sum(sr.sin(k), k, term=True)
    assert sr.gosper_sum((k + 1) ** 128 * (k + 2) ** 128, k) is None
    with pytest.raises(OverflowError, match="limit"):
        sr.gosper_sum((k + 1) ** 128 * (k + 2) ** 128 / (k + 3), k)


@pytest.mark.parametrize("q", [Fraction(3, 2), -2, 1])
def test_geometric_creative_telescoping(q):
    certificate = sr.creative_telescoping_geometric(q)
    assert isinstance(certificate, sr.CreativeTelescopingCertificate)
    assert certificate.geometric_ratio == q
    assert certificate.first_valid_index == 0
    assert certificate.verify()
    coefficients = tuple(
        sr.to_sympy(coefficient) for coefficient in certificate.recurrence_coefficients
    )
    sk = sp.Symbol("k")
    for n in (0, 1, 5):
        assert certificate.verify_at(n)
        totals = [
            sp.summation(sp.Rational(q) ** sk, (sk, 0, n + offset))
            for offset in range(3)
        ]
        assert sum(a * b for a, b in zip(coefficients, totals)) == 0
    if q == 1:
        assert certificate.gosper_certificate is None
        assert certificate.polynomial_antidifference == sr.Symbol("k")
    else:
        assert certificate.gosper_certificate is not None and certificate.gosper_certificate.verify()
        assert certificate.polynomial_antidifference is None
    with pytest.raises(ValueError, match="nonnegative integer domain"):
        certificate.verify_at(-1)


@pytest.mark.parametrize("bounds", [(-2, 5), (4, 1), (2, 1)])
def test_finite_polynomial_geometric_matches_sympy(bounds):
    k = sr.Symbol("k")
    q = Fraction(3, 2)
    term = (2 * k**2 - 3 * k + 1) * sr.Expr(q) ** k
    sk = sp.Symbol("k")
    oracle = (2 * sk**2 - 3 * sk + 1) * sp.Rational(q) ** sk
    result = sr.summation(term, (k, *bounds))
    assert sr.to_sympy(result) == sp.summation(oracle, (sk, *bounds))


@pytest.mark.parametrize("telescoping", [True, False])
def test_finite_rational_summation_matches_sympy(telescoping):
    k = sr.Symbol("k")
    term = 1 / (k * (k + 1)) if telescoping else 1 / k
    sk = sp.Symbol("k")
    assert sr.to_sympy(sr.summation(term, (k, 1, 8))) == sp.summation(
        sr.to_sympy(term), (sk, 1, 8)
    )


def test_polynomial_summation_with_symbolic_bounds():
    k, m, n = (sr.Symbol(name) for name in ("k", "m", "n"))
    term = 3 * k**4 - 2 * k + 5
    sk, sm, sn = sp.symbols("k m n")
    result = sr.summation(term, (k, m, n))
    oracle = sp.summation(sr.to_sympy(term), (sk, sm, sn))
    assert sp.expand(sr.to_sympy(result) - oracle) == 0


def test_summation_rejects_bad_bounds_and_reduced_poles():
    k, n = sr.Symbol("k"), sr.Symbol("n")
    with pytest.raises(ValueError, match="pole"):
        sr.summation(1 / k, (k, 0, 10))
    with pytest.raises(ValueError, match="exact integers"):
        sr.summation(k, (k, 0, Fraction(3, 2)))
    with pytest.raises(NotImplementedError, match="polynomial summand"):
        sr.summation(1 / k, (k, 1, n))
    with pytest.raises(ValueError, match="nonzero"):
        sr.creative_telescoping_geometric(0)
