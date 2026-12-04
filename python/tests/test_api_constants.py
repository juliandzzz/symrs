"""Exact constants at the public Python calculus boundary."""

import pytest
import symrs as sr


def test_pi_is_the_exact_kernel_constant() -> None:
    assert sr.pi == sr.parse_mathematica("Pi")
    assert sr.pi != sr.Symbol("Pi")


def test_infinity_is_immutable_and_signed() -> None:
    positive, negative = sr.oo, -sr.oo

    assert repr(positive) == str(positive) == "oo"
    assert repr(negative) == str(negative) == "-oo"
    assert +positive is positive
    assert +negative is negative
    assert -negative is positive
    assert abs(negative) is positive
    assert positive != negative
    assert positive != float("inf")
    assert positive != "oo"
    assert {positive: 1, negative: -1}[-sr.oo] == -1
    with pytest.raises(AttributeError):
        positive.negative = True


def test_limit_at_signed_infinity() -> None:
    x = sr.Symbol("x")

    assert sr.limit(1 / x, x, sr.oo) == 0
    assert sr.limit(sr.exp(x), x, -sr.oo) == 0


def test_definite_integration_with_exact_pi_bounds() -> None:
    x = sr.Symbol("x")

    half_pi = sr.pi / 2
    assert sr.integrate(sr.sin(x), (x, 0, sr.pi)) == (sr.cos(0) - sr.cos(sr.pi)).simplify()
    assert sr.definite_integrate(sr.cos(x), x, -half_pi, half_pi) == (
        sr.sin(half_pi) - sr.sin(-half_pi)
    ).simplify()
    assert sr.integrate(x, x, sr.E(0), sr.E(2)) == 2


def test_pi_bounds_do_not_bypass_interval_or_domain_checks() -> None:
    x = sr.Symbol("x")

    with pytest.raises(ValueError):
        sr.integrate(sr.sin(x), (x, sr.pi, 0))
    with pytest.raises(NotImplementedError, match="globally smooth"):
        sr.integrate(1 / x, (x, -sr.pi, sr.pi))
    with pytest.raises(NotImplementedError, match="bounds must not carry domain conditions"):
        sr.definite_integrate(sr.sin(x), x, 0, sr.pi * (x / x))
    with pytest.raises(NotImplementedError, match="infinite bounds"):
        sr.integrate(sr.exp(-x), (x, 0, sr.oo))


def test_named_constants_round_trip_through_sympy() -> None:
    sympy = pytest.importorskip("sympy")

    assert sr.from_sympy(sympy.pi) == sr.pi
    assert sr.to_sympy(sr.pi) is sympy.pi
    assert sr.to_sympy(sr.pi / 2) == sympy.pi / 2
    assert sr.from_sympy(sympy.oo) is sr.oo
    assert sr.from_sympy(-sympy.oo) is -sr.oo
    assert sr.to_sympy(sr.oo) is sympy.oo
    assert sr.to_sympy(-sr.oo) is -sympy.oo
    assert sr.to_sympy(sr.sin(sr.pi).simplify()) == 0

    x = sr.Symbol("x")
    assert sr.to_sympy(sr.integrate(sr.sin(x), (x, 0, sr.pi))) == 2
