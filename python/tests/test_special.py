"""Exact and differential tests for the special-function Python API."""

from fractions import Fraction
from itertools import repeat

import pytest
import symrs as sr

sympy = pytest.importorskip("sympy")


def test_imaginary_unit_is_exact_and_distinct_from_a_symbol() -> None:
    assert sr.from_sympy(sympy.I) == sr.I
    assert sr.to_sympy(sr.I) is sympy.I
    assert sr.from_sympy(sympy.Symbol("I")) != sr.I
    assert sr.re(sr.I) == 0
    assert sr.im(sr.I) == 1
    assert sr.conjugate(sr.I) == -sr.I
    assert sr.abs(sr.I) == 1
    assert sr.abs(Fraction(-3, 5)) == sr.rational(3, 5)
    value = sympy.Rational(2, 3) - 5 * sympy.I
    assert sr.to_sympy(sr.from_sympy(value)) == value


@pytest.mark.parametrize("name,reference", [
    ("re", sympy.re),
    ("im", sympy.im),
    ("conjugate", sympy.conjugate),
    ("abs", sympy.Abs),
])
def test_symbolic_complex_function_roundtrip(name, reference) -> None:
    z = sympy.Symbol("z")
    expected = reference(z)
    direct = getattr(sr, name)(sr.from_sympy(z))
    assert direct.kind() == "function"
    assert sr.to_sympy(direct) == expected
    assert sr.to_sympy(sr.from_sympy(expected)) == expected


def test_symbol_assumptions_follow_symbols_through_arithmetic_and_functions() -> None:
    x = sympy.Symbol("x", positive=True, integer=False)
    y = sympy.Symbol("y", negative=True)
    z = sympy.Symbol("z")
    expression = x + y + sympy.conjugate(z) * z
    assert sr.to_sympy(sr.from_sympy(expression)) == expression
    x_cas = sr.from_sympy(x)
    assert x_cas.assumptions == {"positive": True, "integer": False}
    assert sr.to_sympy(sr.polylog(x_cas, sr.from_sympy(y))) == sympy.polylog(x, y)


def test_sympy_bridge_rejects_unrepresentable_symbol_identity() -> None:
    x = sympy.Symbol("x")
    real_x = sympy.Symbol("x", real=True)
    with pytest.raises(TypeError, match="share the name"):
        sr.from_sympy(x + real_x)
    with pytest.raises(TypeError, match="unknown symbol assumption"):
        sr.from_sympy(sympy.Symbol("q", even=True))


def test_trigsimp_reduces_pythagorean_identities() -> None:
    x = sympy.Symbol("x")
    for expression in (
        sympy.sin(x)**2 + sympy.cos(x)**2,
        sympy.cosh(x)**2 - sympy.sinh(x)**2,
    ):
        simplified = sr.trigsimp(sr.from_sympy(expression))
        assert simplified.as_rational() == 1
        assert sr.to_sympy(simplified) == sympy.trigsimp(expression)


@pytest.mark.parametrize("argument", [Fraction(-1, 2), 5, Fraction(7, 2)])
def test_gamma_exact_normalization(argument) -> None:
    value = sr.gamma(argument)
    assert value.function_name() != "gamma"
    assert sr.to_sympy(value) == sympy.gamma(sympy.sympify(argument))


def test_gamma_does_not_reinterpret_a_symbol_named_pi() -> None:
    pi_symbol = sympy.Symbol("pi")
    assert sr.to_sympy(sr.from_sympy(pi_symbol)) == pi_symbol
    assert sr.to_sympy(sr.gamma(sr.from_sympy(pi_symbol))) == sympy.gamma(pi_symbol)


def test_half_integer_gamma_preserves_caller_guards() -> None:
    pi_symbol = sr.Symbol("pi", positive=True)
    argument = sr.rational(1, 2) + (pi_symbol - pi_symbol)
    value = sr.gamma(argument)
    assert value._symbol_assumptions() == {"pi": {"positive": True}}
    assert sr.to_sympy(value) == sympy.sqrt(sympy.pi)


def test_integer_zeta_erf_and_polylog_exact_values() -> None:
    assert sr.zeta(-3) == sr.rational(1, 120)
    assert sr.zeta(-2) == 0
    assert sr.zeta(0) == sr.rational(-1, 2)
    assert sr.erf(0) == 0
    assert sr.polylog(-1, Fraction(1, 2)) == 2
    assert sr.to_sympy(sr.zeta(2)) == sympy.zeta(2)
    assert sr.to_sympy(sr.erfc(0)) == sympy.erfc(0)


@pytest.mark.parametrize("name,reference,prefix", [
    ("gamma", sympy.gamma, ()),
    ("digamma", sympy.digamma, ()),
    ("polygamma", sympy.polygamma, (2,)),
    ("erf", sympy.erf, ()),
    ("erfc", sympy.erfc, ()),
    ("besselj", sympy.besselj, (-3,)),
    ("bessely", sympy.bessely, (-3,)),
    ("besseli", sympy.besseli, (-3,)),
    ("besselk", sympy.besselk, (-3,)),
    ("polylog", sympy.polylog, (3,)),
    ("elliptic_k", sympy.elliptic_k, ()),
    ("elliptic_e", sympy.elliptic_e, ()),
    ("legendre_p", sympy.legendre, (3,)),
    ("chebyshev_t", sympy.chebyshevt, (3,)),
    ("hermite_h", sympy.hermite, (3,)),
    ("laguerre_l", sympy.laguerre, (3,)),
])
def test_special_function_parity(name, reference, prefix) -> None:
    x = sympy.Symbol("x")
    expected = reference(*prefix, x)
    direct = getattr(sr, name)(*prefix, sr.from_sympy(x))
    assert sr.to_sympy(direct) == expected
    assert sr.to_sympy(sr.from_sympy(expected)) == expected


def test_elliptic_parameter_matches_sympy_not_native_modulus() -> None:
    m = Fraction(1, 4)
    exact_m = sympy.Rational(1, 4)
    assert sr.to_sympy(sr.elliptic_k(m)) == sympy.elliptic_k(exact_m)
    assert sr.to_sympy(sr.elliptic_e(m)) == sympy.elliptic_e(exact_m)


def test_legendre_exact_value_and_non_symbol_argument() -> None:
    assert sr.legendre_p(3, Fraction(1, 2)) == sr.rational(-7, 16)
    x = sympy.Symbol("x")
    argument = x + 2
    value = sr.to_sympy(sr.legendre_p(3, sr.from_sympy(argument)))
    assert sympy.expand(value - sympy.legendre(3, argument)) == 0


def test_hypergeometric_preserves_parameter_groups() -> None:
    x = sympy.Symbol("x")
    expected = sympy.hyper((1, sympy.Rational(3, 2)), (4,), x)
    native = sr.hyper((1, Fraction(3, 2)), (4,), sr.from_sympy(x))
    assert native.function_name() == "HypergeometricPFQ"
    assert native.function_args()[:2] == [sr.integer(2), sr.integer(1)]
    assert sr.to_sympy(native) == expected
    assert sr.to_sympy(sr.from_sympy(expected)) == expected
    assert sr.to_sympy(sr.hyper((), (), 0)) == sympy.hyper((), (), 0)


def test_malformed_hypergeometric_head_is_rejected_by_bridge() -> None:
    malformed = sr.func("HypergeometricPFQ", 2, 0, 1, 0)
    with pytest.raises(ValueError, match="parameter counts"):
        sr.to_sympy(malformed)


@pytest.mark.parametrize("operation,args,message", [
    ("gamma", (0,), "pole"),
    ("zeta", (1,), "pole"),
    ("besselk", (1, 0), "positive"),
    ("elliptic_k", (2,), "real domain"),
    ("hyper", ([1], [0], 0), "non-positive integer"),
])
def test_rust_domain_and_resource_errors_reach_python(operation, args, message) -> None:
    with pytest.raises(ValueError, match=message):
        getattr(sr, operation)(*args)


def test_legendre_p_scales_past_legacy_degree_1024() -> None:
    assert sr.legendre_p(1025, 0) == sr.integer(0)


def test_hypergeometric_bounds_iterables_before_collection() -> None:
    with pytest.raises(ValueError, match="upper parameter count"):
        sr.hyper(repeat(1), (), 0)
