"""Python contracts for exact transforms and local expansions."""

from fractions import Fraction
from operator import add, mul, sub, truediv

import pytest
import symrs as sr


@pytest.mark.parametrize(
    "name",
    [
        "AsymptoticSeries",
        "dirac_delta",
        "fourier_transform",
        "heaviside",
        "inverse_fourier_transform",
        "inverse_laplace_transform",
        "inverse_mellin_transform",
        "laplace_transform",
        "mellin_transform",
        "multivariate_taylor",
        "residue",
    ],
)
def test_calculus_exports_are_available_at_top_level(name):
    assert name in sr.calculus.__all__
    assert name in sr.__all__
    assert getattr(sr, name) is getattr(sr.calculus, name)


def test_distributions_use_exact_symmetric_step_convention():
    x = sr.Symbol("x")

    assert sr.dirac_delta(x) == sr.parse("DiracDelta(x)")
    assert sr.dirac_delta(0) == sr.parse("DiracDelta(0)")
    assert sr.dirac_delta(Fraction(-3, 2)) == 0
    assert sr.heaviside(x) == sr.parse("Heaviside(x)")
    assert sr.heaviside(-2) == 0
    assert sr.heaviside(0) == Fraction(1, 2)
    assert sr.heaviside(2) == 1


def test_fourier_shifted_impulse_has_ordinary_frequency_normalization():
    x = sr.Symbol("x")
    shifted_impulse = sr.dirac_delta(2 * x - 4)

    spectrum = sr.fourier_transform(shifted_impulse, x, "k")

    assert spectrum is not None and spectrum == sr.parse("1/2*exp(-4*Pi()*I()*k)")
    recovered = sr.inverse_fourier_transform(spectrum, "k", x)
    assert recovered is not None
    assert recovered.without_conditions() == sr.dirac_delta(x - 2) / 2
    assert "nonzero(Pi)" in recovered.conditions


@pytest.mark.parametrize(
    "transform",
    [
        sr.fourier_transform,
        sr.inverse_fourier_transform,
        sr.mellin_transform,
        sr.inverse_mellin_transform,
        sr.laplace_transform,
        sr.inverse_laplace_transform,
    ],
)
def test_transforms_distinguish_unsupported_forms_from_invalid_python_types(transform):
    x = sr.Symbol("x")
    assert transform(sr.func("UnrecognizedTransformInput", x), x, "s") is None
    with pytest.raises(TypeError, match="expected a symbol expression"):
        transform(1, x + 1, "s")


def test_mellin_reports_bounded_and_unbounded_strips():
    x = sr.Symbol("x")
    m1 = sr.mellin_transform(sr.exp(-x), x, "s")
    assert m1 is not None
    image, strip = m1
    assert image == sr.parse("Gamma(s)")
    assert strip == (0, None)

    m2 = sr.mellin_transform(1 / (1 + x), x, "s")
    assert m2 is not None
    image, strip = m2
    assert image == sr.parse("Gamma(s)*Gamma(1-s)")
    assert strip == (0, 1)

    recovered = sr.inverse_mellin_transform(image, "s", x, strip=strip)
    assert recovered is not None and recovered == sr.inverse_mellin_transform(image, "s", x)
    assert recovered.without_conditions() == (1 / (1 + x)).without_conditions()


def test_inverse_mellin_accepts_distinct_contours_for_one_rational_image():
    x = sr.Symbol("x")
    image = sr.parse("s^-2")

    left = sr.inverse_mellin_transform(image, "s", x, strip=(None, 0))
    right = sr.inverse_mellin_transform(image, "s", x)
    assert left is not None
    (step,) = [term for term in left.operands() if term.function_name() == "Heaviside"]
    (argument,) = step.function_args()
    assert argument.expand() == x - 1
    assert sr.log(x) in left.operands()
    assert right == -sr.heaviside(1 - x) * sr.log(x)
    assert sr.inverse_mellin_transform(image, "s", "x", strip=(-1, 1)) is None
    with pytest.raises(ValueError, match="nonempty open Mellin strip"):
        sr.inverse_mellin_transform(image, "s", "x", strip=(1, 0))


def test_laplace_preserves_impulse_mass_and_causal_inverse():
    t = sr.Symbol("t")
    image = sr.laplace_transform(sr.dirac_delta(2 * t - 4), t, "s")
    assert image is not None and image == sr.parse("1/2*exp(-2*s)")

    recovered = sr.inverse_laplace_transform(image, "s", t)
    assert recovered is not None
    assert recovered.without_conditions() == sr.dirac_delta(t - 2) / 2
    assert "symrs::math::laplace_time_nonnegative(t)" in recovered.conditions
    assert sr.laplace_transform(recovered, t, "s") == image
    assert sr.laplace_transform(sr.dirac_delta(t + 2), t, "s") == 0


def test_laplace_delay_retains_convergence_condition():
    image = sr.laplace_transform(sr.parse("Heaviside(t-2)*(t-2)^2"), "t", "s")
    assert image is not None
    assert image.without_conditions() == sr.parse("2*exp(-2*s)*s^-3").without_conditions()
    assert "symrs::math::laplace_re_part_greater_than(s, 0)" in image.conditions


def test_residue_handles_transcendental_and_complex_poles():
    z = sr.Symbol("z")
    assert sr.residue(sr.exp(z) / z**3, z, 0) == Fraction(1, 2)
    i = sr.parse("I()")
    assert sr.residue(sr.parse("(1+z^2)^-2"), "z", i) == -i / 4
    assert sr.residue(sr.exp(z), z, Fraction(1, 2)) == 0


@pytest.mark.parametrize("point", [sr.oo, float("inf"), "oo"])
def test_infinite_residue_negates_sum_of_finite_residues(point):
    f = sr.parse("(2*z+1)*z^-1*(z-1)^-1")
    infinity = sr.residue(f, "z", point)

    assert infinity == -2
    assert sr.residue(f, "z", 0) + sr.residue(f, "z", 1) + infinity == 0


def test_residue_accepts_only_exact_finite_points_or_positive_infinity():
    z = sr.Symbol("z")
    with pytest.raises(TypeError, match="exact point"):
        sr.residue(1 / z, z, 0.0)
    with pytest.raises(ValueError, match="use oo"):
        sr.residue(1 / z, z, -sr.oo)


def test_residue_rejects_an_unsupported_center_and_nonmeromorphic_germ():
    z = sr.Symbol("z")
    with pytest.raises(ValueError, match="unsupported residue center"):
        sr.residue(1 / z, z, sr.sin(sr.Symbol("center")))
    with pytest.raises(NotImplementedError):
        sr.residue(sr.exp(z), z, sr.oo)


def test_multivariate_taylor_uses_total_degree_at_shifted_centers():
    x, y = sr.Symbol("x"), sr.Symbol("y")
    expr = sr.exp((x - 1) * (y + 1))
    point = [(x, 1), ("y", -1)]

    polynomial, remainder_order = sr.multivariate_taylor(expr, point, 4)

    expected = 1 + (x - 1) * (y + 1) + (x - 1) ** 2 * (y + 1) ** 2 / 2
    assert polynomial.expand() == expected.expand()
    assert remainder_order == 5


def test_multivariate_taylor_rejects_invalid_points_and_excess_order():
    x = sr.Symbol("x")
    with pytest.raises(ValueError, match="each exactly once"):
        sr.multivariate_taylor(x, [(x, 0), ("x", 0)], 2)
    with pytest.raises(ValueError, match="independent"):
        sr.multivariate_taylor(x, [(x, x)], 2)
    poly, remainder = sr.multivariate_taylor(x, [(x, 0)], 33)
    assert poly == x and remainder == 34


@pytest.mark.parametrize(
    ("operator", "expected"),
    [
        (add, "2*x+x^2+O(x^3)"),
        (sub, "3*x^2+O(x^3)"),
        (mul, "x^2+x^3+O(x^4)"),
        (truediv, "1+3*x+O(x^2)"),
    ],
)
def test_asymptotic_arithmetic_propagates_precision(operator, expected):
    x = sr.Symbol("x")
    a = sr.AsymptoticSeries(x, [(1, 1), (2, 2)], remainder=4)
    b = sr.AsymptoticSeries("x", [(1, 1), (2, -1)], remainder=3)

    assert operator(a, b).to_expr() == sr.parse(expected)


def test_asymptotic_remove_o_returns_an_exact_polynomial_without_mutating_source():
    terms = [(-1, Fraction(1, 2)), (-1, Fraction(1, 6)), (1, 1)]
    series = sr.AsymptoticSeries("x", terms, remainder=2)

    assert series.remove_o().to_expr() == sr.parse("2/3*x^-1+x")
    assert series.to_expr() == sr.parse("2/3*x^-1+x+O(x^2)")


def test_asymptotic_from_expr_retains_laurent_terms_and_cutoff():
    x = sr.Symbol("x")
    expansion = sr.AsymptoticSeries.from_expr(sr.exp(x) / x, x, 1)
    assert expansion.to_expr() == sr.parse("x^-1+1+1/2*x+O(x^2)")


def test_asymptotic_rejects_invalid_cutoffs_coefficients_and_operations():
    series = sr.AsymptoticSeries("x", [(0, 1)])
    with pytest.raises(ValueError, match="not below the Big-O cutoff"):
        sr.AsymptoticSeries("x", [(2, 1)], remainder=2)
    with pytest.raises(TypeError, match=r"int or fractions\.Fraction"):
        sr.AsymptoticSeries("x", [(1, 0.5)])  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="different variables"):
        series + sr.AsymptoticSeries("y", [(0, 1)])
    with pytest.raises(ZeroDivisionError, match="known nonzero leading coefficient"):
        series / sr.AsymptoticSeries("x", [], remainder=3)
    high = sr.AsymptoticSeries.from_expr(1, "x", 257)
    assert high.to_expr() == sr.parse("1+O(x^258)")
