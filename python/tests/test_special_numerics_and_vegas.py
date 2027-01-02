"""M4/M5 special-function and adaptive VEGAS bridge tests."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
import symrs as sr
from symrs.numerics import (
    IterationEstimate,
    NumericalIntegrator,
    Sample,
    VegasResult,
)
from symrs.special import (
    associated_laguerre,
    chebyshev_t,
    chebyshev_u,
    eval_special,
    eval_special_batch,
    hermite_h,
    hermite_he,
    laguerre_l,
    polygamma,
)

ORTHOGONAL_FAMILIES = [
    (chebyshev_t, "chebyshevt"),
    (chebyshev_u, "chebyshevu"),
    (hermite_h, "hermite"),
    (hermite_he, "hermite_prob"),
    (laguerre_l, "laguerre"),
]

EVAL_CASES = [
    ("gamma", 0.5, None, lambda sympy: math.sqrt(math.pi)),
    ("lgamma", 3.2, None, lambda sympy: math.lgamma(3.2)),
    ("digamma", 2.5, None, lambda sympy: float(sympy.N(sympy.digamma(2.5)))),
    ("polygamma", 2.5, 1, lambda sympy: float(sympy.N(sympy.polygamma(1, 2.5)))),
    ("zeta", 2.5, None, lambda sympy: float(sympy.N(sympy.zeta(2.5)))),
    ("erf", 0.3, None, lambda sympy: math.erf(0.3)),
    ("erfc", 0.7, None, lambda sympy: math.erfc(0.7)),
    ("erfi", 0.4, None, lambda sympy: float(sympy.N(sympy.erfi(0.4)))),
    ("besselj", 3.5, 2, lambda sympy: float(sympy.N(sympy.besselj(2, 3.5)))),
    ("bessely", 4.2, 1, lambda sympy: float(sympy.N(sympy.bessely(1, 4.2)))),
    ("besseli", 1.5, 0, lambda sympy: float(sympy.N(sympy.besseli(0, 1.5)))),
    ("besselk", 3.0, 2, lambda sympy: float(sympy.N(sympy.besselk(2, 3.0)))),
    ("elliptic_k", 0.25, None, lambda sympy: float(sympy.N(sympy.elliptic_k(0.25)))),
    ("elliptic_e", 0.5, None, lambda sympy: float(sympy.N(sympy.elliptic_e(0.5)))),
    ("exp_integral_ei", 1.5, None, lambda sympy: float(sympy.N(sympy.Ei(1.5)))),
    ("sin_integral", 2.0, None, lambda sympy: float(sympy.N(sympy.Si(2.0)))),
    ("cos_integral", 3.0, None, lambda sympy: float(sympy.N(sympy.Ci(3.0)))),
    ("fresnel_s", 1.2, None, lambda sympy: float(sympy.N(sympy.fresnels(1.2)))),
    ("fresnel_c", 0.8, None, lambda sympy: float(sympy.N(sympy.fresnelc(0.8)))),
    ("dilog", 0.5, None, lambda sympy: float(sympy.N(sympy.polylog(2, 0.5)))),
]


def require_sympy():
    return pytest.importorskip("sympy")


def assert_sympy_equal(expression, expected) -> None:
    sympy = require_sympy()
    difference = sympy.expand(sr.to_sympy(expression) - expected)
    assert difference == 0


@pytest.mark.parametrize("native,reference_name", ORTHOGONAL_FAMILIES)
def test_orthogonal_polynomials_match_sympy(native, reference_name) -> None:
    sympy = require_sympy()
    reference = getattr(sympy, reference_name)
    x = sympy.Symbol("x")
    native_x = sr.Symbol("x")
    for degree in range(7):
        assert_sympy_equal(native(degree, native_x), reference(degree, x))


@pytest.mark.parametrize("native,reference_name", ORTHOGONAL_FAMILIES)
def test_orthogonal_polynomials_evaluate_exact_rationals(
    native, reference_name
) -> None:
    sympy = require_sympy()
    reference = getattr(sympy, reference_name)
    expected = reference(4, sympy.Rational(1, 2))
    assert sr.to_sympy(native(4, Fraction(1, 2))) == expected


def test_associated_laguerre_matches_sympy_and_keeps_symbolic_alpha() -> None:
    sympy = require_sympy()
    x = sympy.Symbol("x")
    alpha = sympy.Symbol("alpha")
    for degree in range(5):
        value = associated_laguerre(degree, sr.Symbol("alpha"), sr.Symbol("x"))
        assert_sympy_equal(value, sympy.assoc_laguerre(degree, alpha, x))
    rational = associated_laguerre(3, Fraction(1, 2), sr.Symbol("x"))
    assert_sympy_equal(rational, sympy.assoc_laguerre(3, sympy.Rational(1, 2), x))


def test_associated_laguerre_does_not_capture_alpha_in_the_argument() -> None:
    sympy = require_sympy()
    # A symbolic alpha named x must survive substituting the polynomial variable.
    value = associated_laguerre(2, sr.Symbol("x"), sr.Symbol("y"))
    expected = sympy.assoc_laguerre(2, sympy.Symbol("x"), sympy.Symbol("y"))
    assert_sympy_equal(value, expected)


def test_orthogonal_polynomial_scales_past_legacy_degree_1024() -> None:
    assert chebyshev_u(1025, sr.integer(0)) == sr.integer(0)
    assert chebyshev_u(1025, sr.integer(1)) == sr.integer(1026)


@pytest.mark.parametrize(
    "order,argument",
    [
        (1, 1),
        (1, Fraction(1, 2)),
        (1, Fraction(3, 2)),
        (2, 3),
        (2, Fraction(3, 2)),
        (3, Fraction(5, 2)),
        (4, Fraction(3, 2)),
    ],
)
def test_polygamma_exact_reduction(order, argument) -> None:
    sympy = require_sympy()
    value = polygamma(order, argument)
    native = sr.to_sympy(value)
    assert native.func != sympy.polygamma
    expected = sympy.polygamma(order, sympy.sympify(argument))
    assert abs(float(native.evalf(30) - expected.evalf(30))) < 1e-20


def test_polygamma_symbolic_head_and_domain_errors() -> None:
    sympy = require_sympy()
    x = sympy.Symbol("x")
    assert sr.to_sympy(polygamma(2, sr.Symbol("x"))) == sympy.polygamma(2, x)
    assert sr.to_sympy(polygamma(0, sr.Symbol("x"))) == sympy.digamma(x)
    with pytest.raises(ValueError, match="positive"):
        polygamma(1, 0)
    with pytest.raises(ValueError, match="nonnegative"):
        polygamma(-1, 1)


@pytest.mark.parametrize("name,x,order,expected", EVAL_CASES)
def test_eval_special_matches_sympy(name, x, order, expected) -> None:
    sympy = require_sympy()
    assert eval_special(name, x, order) == pytest.approx(
        expected(sympy), rel=1e-12, abs=1e-12
    )


def test_eval_special_aliases_and_optional_bessel_order() -> None:
    sympy = require_sympy()
    assert eval_special("Log-Gamma", 3.2) == pytest.approx(math.lgamma(3.2))
    assert eval_special("Erfi", 0.4) == pytest.approx(float(sympy.N(sympy.erfi(0.4))))
    assert eval_special("besselj", 3.5) == pytest.approx(
        float(sympy.N(sympy.besselj(0, 3.5)))
    )
    assert eval_special("ei", 1.5) == pytest.approx(float(sympy.N(sympy.Ei(1.5))))


def test_eval_special_batch_matches_scalar_and_keeps_order() -> None:
    points = [index / 100.0 for index in range(300)]
    values = eval_special_batch("erf", points)
    assert len(values) == len(points)
    assert values == pytest.approx(
        [math.erf(point) for point in points], rel=1e-14, abs=1e-15
    )
    assert eval_special_batch("erf", []) == []
    assert eval_special_batch("erf", [0.25]) == pytest.approx([math.erf(0.25)])


def test_eval_special_logarithmic_integral_values_and_domain() -> None:
    expected = [-0.378671043061088, 1.0451637801174928]
    for name in ("log_integral", "logintegral", "li"):
        assert eval_special(name, 2.0) == pytest.approx(expected[1], rel=1e-14)
        assert eval_special_batch(name, [0.5, 2.0]) == pytest.approx(expected, rel=1e-14)
    with pytest.raises(ValueError, match="pole at point 1"):
        eval_special_batch("li", [0.5, 1.0, 2.0])
    for outside in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="outside the finite real domain"):
            eval_special("li", outside)


def test_eval_special_batch_reports_the_failing_index() -> None:
    with pytest.raises(ValueError, match=r"at point 1"):
        eval_special_batch("gamma", [0.5, 0.0])


def test_eval_special_rejects_bad_names_orders_and_domains() -> None:
    with pytest.raises(ValueError, match="unknown special function"):
        eval_special("nope", 1.0)
    with pytest.raises(ValueError, match="requires an integer order"):
        eval_special("polygamma", 1.0)
    with pytest.raises(ValueError, match="does not take an order"):
        eval_special("gamma", 1.0, 3)
    with pytest.raises(ValueError, match="order 2"):
        eval_special("polylog", 0.5, 3)
    with pytest.raises(ValueError, match="outside"):
        eval_special("gamma", float("nan"))
    with pytest.raises(ValueError, match="pole"):
        eval_special("zeta", 1.0)


def exact_gaussian(center: float, precision: float) -> float:
    scale = math.sqrt(precision)
    return (
        math.sqrt(math.pi)
        / (2.0 * scale)
        * (math.erf(center * scale) + math.erf((1.0 - center) * scale))
    )


def test_numerical_integrator_defaults_and_result_fields() -> None:
    result = (
        NumericalIntegrator.continuous(1)
        .with_seed(11)
        .integrate(
            lambda sample: 3.0 * sample.c[0] ** 2,
            n_iter=4,
            n_samples=2048,
            damping=0.5,
        )
    )
    assert isinstance(result, VegasResult)
    assert result.avg == pytest.approx(1.0, rel=0.05)
    assert result.err > 0.0
    assert result.evaluations == 4 * 2048
    assert math.isfinite(result.chi_sq) and result.chi_sq >= 0.0
    assert math.isfinite(result.chi_sq_per_dof) and result.chi_sq_per_dof >= 0.0


def test_numerical_integrator_default_run_sizes() -> None:
    result = NumericalIntegrator.unit().with_seed(2).integrate(lambda sample: 7.0)
    assert result.avg == pytest.approx(7.0, rel=1e-12)
    assert result.evaluations == 8 * 10_000
    assert result.err == 0.0


def test_vegas_one_dimensional_gaussian_within_three_sigma() -> None:
    grid = NumericalIntegrator.continuous(1, 32).with_seed(19)
    result = grid.integrate(
        lambda sample: math.exp(-50.0 * (sample.c[0] - 0.5) ** 2),
        n_iter=7,
        n_samples=18_000,
        damping=0.45,
    )
    assert result.err > 0.0
    assert abs(result.avg - exact_gaussian(0.5, 50.0)) <= 3.0 * result.err


def test_sample_fields_and_seeded_stream() -> None:
    grid = NumericalIntegrator.continuous(2, 8).with_seed(7)
    first = grid.sample(4)
    second = grid.sample(4)
    assert all(isinstance(sample, Sample) for sample in first)
    assert all(len(sample.c) == 2 for sample in first)
    assert all(sample.weight > 0.0 for sample in first)
    replay = NumericalIntegrator.continuous(2, 8).with_seed(7).sample(4)
    assert [sample.c for sample in replay] == [sample.c for sample in first]
    assert [sample.c for sample in second] != [sample.c for sample in first]
    explicit = grid.sample(3, seed=99)
    assert [sample.c for sample in explicit] == [
        sample.c for sample in grid.sample(3, seed=99)
    ]


def test_add_training_samples_returns_batch_estimate_and_update() -> None:
    grid = NumericalIntegrator.continuous(1, 16).with_seed(3)
    samples = grid.sample(4000, seed=5)
    values = [3.0 * sample.c[0] ** 2 for sample in samples]
    estimate = grid.add_training_samples(samples, values)
    assert isinstance(estimate, IterationEstimate)
    assert estimate.evaluations == 4000
    assert estimate.avg == pytest.approx(1.0, rel=0.1)
    assert estimate.err > 0.0
    grid.update()


def test_export_import_round_trip_and_merge_matches_serial_training() -> None:
    base = NumericalIntegrator.continuous(1, 16).with_seed(4)
    samples = base.sample(300, seed=8)
    values = [sample.c[0] ** 2 for sample in samples]
    payload = base.export_grid()
    assert isinstance(payload, bytes)
    restored = NumericalIntegrator.import_grid(payload)
    assert restored.export_grid() == payload

    left = NumericalIntegrator.import_grid(payload)
    right = NumericalIntegrator.import_grid(payload)
    left.add_training_samples(samples, values)
    right.add_training_samples(samples, values)
    left.merge(right)

    serial = NumericalIntegrator.import_grid(payload)
    serial.add_training_samples(samples, values)
    serial.add_training_samples(samples, values)
    left.update()
    serial.update()
    assert left.export_grid() == serial.export_grid()


def test_discrete_integer_bins_sum_unit_channels() -> None:
    selector = NumericalIntegrator.discrete(2).with_seed(4)
    result = selector.integrate(
        lambda sample: 1.0, n_iter=4, n_samples=2000, damping=0.5
    )
    assert result.avg == pytest.approx(2.0, rel=0.05)
    assert all(len(sample.d) == 1 for sample in selector.sample(16))


def test_nested_discrete_channels_and_paths() -> None:
    inner = NumericalIntegrator.discrete(
        [NumericalIntegrator.unit(), NumericalIntegrator.continuous(1, 8)]
    )
    outer = NumericalIntegrator.discrete(
        [NumericalIntegrator.continuous(1, 8), inner]
    ).with_seed(17)
    result = outer.integrate(
        lambda sample: 1.0 if sample.d == [0] else 2.0,
        n_iter=6,
        n_samples=6000,
        damping=0.5,
    )
    assert result.avg == pytest.approx(5.0, rel=0.1)
    assert {len(sample.d) for sample in outer.sample(64)} == {1, 2}


def test_numerical_integrator_error_paths() -> None:
    with pytest.raises(ValueError, match="positive dimensions"):
        NumericalIntegrator.continuous(0)
    with pytest.raises(ValueError, match="at least one channel"):
        NumericalIntegrator.discrete(0)
    with pytest.raises(ValueError, match="damping"):
        NumericalIntegrator.continuous(1).update(-1.0)
    with pytest.raises(ValueError, match="at least one iteration"):
        NumericalIntegrator.continuous(1).integrate(
            lambda sample: 0.0, n_iter=0, n_samples=10
        )
    grid = NumericalIntegrator.continuous(1, 4)
    with pytest.raises(ValueError, match="different lengths"):
        grid.add_training_samples(grid.sample(2), [1.0])
    with pytest.raises(TypeError, match="callable"):
        grid.integrate(3.5)  # ty: ignore[invalid-argument-type]


def test_integrand_errors_propagate_unchanged() -> None:
    grid = NumericalIntegrator.continuous(1, 8).with_seed(1)

    def raises(sample):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        grid.integrate(raises, n_iter=2, n_samples=100)
    with pytest.raises(TypeError):
        grid.integrate(lambda sample: object(), n_iter=2, n_samples=100)  # ty: ignore[invalid-argument-type]
