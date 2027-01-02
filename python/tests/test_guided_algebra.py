"""Algebraic presentations and guided local antiderivatives through the public API."""

import math

import pytest
import symrs as sr


@pytest.mark.parametrize(("head", "denominator"), [("sin", 12), ("cos", 15), ("cos", 17)])
def test_constructible_angles_select_the_correct_radical(head: str, denominator: int) -> None:
    value = sr.simplify(getattr(sr, head)(sr.pi / denominator))
    assert "sin(" not in str(value) and "cos(" not in str(value)
    assert value.as_rational() is None
    assert float(value) == pytest.approx(getattr(math, head)(math.pi / denominator), abs=1e-14)


def test_rationalization_and_three_level_denesting() -> None:
    a, x, y = sr.symbols("a x y")
    c = y ** sr.Q(1, 3)
    value = sr.radsimp(a / (x + c))
    assert sr.denom(value).without_conditions().equals(x**3 + y)
    assert (value * (x**3 + y)).without_conditions().equals(a * (x**2 - x * c + c**2))
    root = sr.sqrt(2)
    tower = sr.sqrt(4 + root + 2 * sr.sqrt(4 + 2 * root))
    denested = sr.sqrtdenest(tower)
    assert denested.without_conditions() == (sr.sqrt(2 + root) + root).without_conditions()
    assert denested.conditions == []


def test_parametric_minimal_polynomial_and_cubic_branch() -> None:
    a, b, x = sr.symbols("a b x")
    polynomial = sr.minimal_polynomial(sr.sqrt(a) + sr.sqrt(b), x)
    assert polynomial.expand() == (x**4 - 2 * (a + b) * x**2 + (a - b)**2).expand()
    coefficients = [a, 1, 0, 1]
    generic = sr.radical_roots(coefficients)
    assert generic and all("principal_power" in str(value) for value, _ in generic)
    facts = sr.Assumptions()
    facts.real(a)
    roots = sr.radical_roots(coefficients, assumptions=facts)
    assert roots and len(roots) == 3
    assert all("principal_power" not in str(value) and count == 1 for value, count in roots)
    assert sr.radical_roots(x**3 + x + a, x, assumptions=facts) == roots


def test_scoped_radical_roots_honor_explicit_overrides() -> None:
    a, x = sr.symbols("a x")
    coefficients = [a, 1, 0, 1]
    generic = sr.radical_roots(coefficients)
    with sr.assuming(a > 0) as facts:
        scoped = sr.radical_roots(iter(coefficients))
        assert scoped and scoped != generic
        assert sr.radical_roots(coefficients, facts) == scoped
        assert sr.radical_roots(x**3 + x + a, x) == scoped
        assert sr.radical_roots(coefficients, assumptions=sr.Assumptions()) == generic
    assert sr.radical_roots(coefficients) == generic


def test_flat_roots_are_univariate_and_preserve_domain() -> None:
    x, y = sr.symbols("x y")
    assert sr.solve(sr.Eq(x**2, 4), values=True) == [-2, 2]
    assert sr.solve(x**2 + 1, "x", domain=sr.Reals, values=True) == []
    with pytest.raises(TypeError, match="single equation"):
        sr.solve([x - 1, y - 2], x, values=True)  # ty: ignore[no-matching-overload]
    with pytest.raises(TypeError, match="single symbol"):
        sr.solve(x + y, [x, y], values=True)  # ty: ignore[no-matching-overload]
    with pytest.raises(ValueError, match="exactly one variable"):
        sr.solve(x + y, values=True)


def test_guided_integrals_verify_the_original_derivative() -> None:
    x, u = sr.symbols("x u")
    primitive = sr.integrate_by_parts(x, sr.exp(x), x)
    assert sr.diff(primitive, x).equals(x * sr.exp(x))
    integrand = 2 * x * sr.cos(x**2)
    primitive = sr.substitute_integral(integrand, x, x**2, u)
    assert sr.diff(primitive, x).equals(integrand)
    with pytest.raises(ValueError, match="fresh"):
        sr.substitute_integral(integrand, x, x**2, x)


def test_signed_semicircle_and_inverse_trig_product() -> None:
    x, r = sr.symbols("x r")
    area = sr.integrate(sr.sqrt(r**2 - x**2), (x, -r, r))
    assert area == sr.pi * r * sr.E("abs(r)") / 2
    assert area.eval_f64({r: -2}) == pytest.approx(-2 * math.pi)
    assert sr.abs(r).to_latex() in area.to_latex()
    integrand = sr.acos(x) * sr.asin(x)
    primitive = sr.integrate(integrand, x)
    assert sr.diff(primitive, x).equals(integrand)
