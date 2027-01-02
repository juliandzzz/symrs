"""Behavioural tests for the differential-equation flow bindings."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
import symrs.hep as hep
from symrs import S

EULER_GAMMA = 0.5772156649015329
PI = math.pi


def series(min_power: int, values) -> hep.LaurentSeries:
    return hep.LaurentSeries(min_power, [complex(value) for value in values])


def max_error(value: hep.LaurentSeries, reference) -> float:
    """Largest absolute deviation over the powers -1, 0, 1, ..."""
    return max(
        abs(value.coefficient(power) - expected)
        for power, expected in zip(range(-1, len(reference) - 1), reference)
    )


def dilog_series(z: float) -> float:
    return sum(z**n / (n * n) for n in range(96, 0, -1))


def bubble_reference(rho: float) -> list[float]:
    """Log moments of 1 + rho x(1 - x); coefficients of epsilon^-1, 0, 1."""
    r = math.sqrt(rho / (rho + 4.0))
    t = math.atanh(r)
    log_a = math.log1p(rho / 4.0)
    log_b = -log_a
    j = r * log_b - 2.0 * r + 2.0 * t
    li2 = dilog_series(-math.exp(-2.0 * t))
    k = -t * t + 2.0 * math.log(2.0) * t - li2 - PI * PI / 12.0
    j2 = r * log_b * log_b - 4.0 * j + 4.0 * k
    mean_log = log_a + j / r
    mean_log_squared = log_a * log_a + (2.0 * log_a * j + j2) / r
    return [
        1.0,
        -EULER_GAMMA - mean_log,
        0.5 * (EULER_GAMMA * EULER_GAMMA + mean_log_squared)
        + PI * PI / 12.0
        + EULER_GAMMA * mean_log,
    ]


def sunrise_reference(rho: float) -> list[float]:
    """-rho^(1 - 2 eps) Gamma(-1 + 2 eps) Gamma(1 - eps)^3 / Gamma(3 - 3 eps)."""
    leading = rho / 4.0
    log_linear = 6.5 - 2.0 * (EULER_GAMMA + math.log(rho))
    log_quadratic = 61.0 / 8.0 - PI * PI / 6.0
    return [
        leading,
        leading * log_linear,
        leading * (log_quadratic + 0.5 * log_linear * log_linear),
    ]


def test_equal_mass_bubble_auxiliary_and_kinematic_flow() -> None:
    """AMFlow boundary construction and DiffExp transport match the closed form."""
    rho, epsilon, eta = S("rho", "eps", "eta")
    family = hep.IntegralFamily.equal_mass_bubble(1, -rho)
    system = hep.DifferentialEquationSystem.from_family(
        family, [[1, 0], [1, 1]], rho, epsilon, r_max=2, s_max=1
    )
    assert system.dimension == 2
    assert system.parameter == "rho"
    assert system.epsilon == "eps"
    assert system.basis == [[1, 0], [1, 1]]
    assert [len(row) for row in system.matrix] == [2, 2]
    assert system.singular_poles() == pytest.approx([complex(-4.0), complex(0.0)])

    options = hep.EvaluationOptions(threads=1)
    evaluator = hep.IntegralEvaluator(system, options)
    auxiliary = hep.AuxiliaryMassFlow.equal_mass_bubble(
        Fraction(1, 2), 1, eta, epsilon, r_max=2, s_max=1
    )
    assert auxiliary.system.parameter == "eta"

    maximum_seed_error = 0.0
    maximum_bubble_error = 0.0
    for z in (8 + 0j, 8j):
        asymptotic = hep.equal_mass_bubble_seed(0.5, 1.0, z, options.epsilon_order)
        seed, estimates = auxiliary.physical_boundary(asymptotic, 0.5, options)
        assert all(math.isfinite(error) and error >= 0.0 for error in estimates)
        maximum_seed_error = max(
            maximum_seed_error, max_error(seed.values[1], bubble_reference(0.5))
        )
        for point in (2.0, 5.0):
            values, estimates = evaluator.evaluate(seed, point)
            assert all(math.isfinite(error) for error in estimates)
            maximum_bubble_error = max(
                maximum_bubble_error, max_error(values[1], bubble_reference(point))
            )
            seed = hep.BoundarySeed(point, values)

    assert maximum_seed_error < 1e-10
    assert maximum_bubble_error < 1e-10


def test_boundary_cache_round_trip_and_insert_semantics(tmp_path) -> None:
    source = hep.BoundarySeed(Fraction(1, 2), [series(-1, [0.125, -0.25, 0.75])])
    cache = hep.BoundaryCache()
    assert len(cache) == 0
    assert not cache
    assert cache.get("missing") is None
    assert cache.insert("sunrise", source) is None
    assert len(cache) == 1
    assert "sunrise" in cache

    path = tmp_path / "boundaries.cache"
    cache.save(path)
    loaded = hep.BoundaryCache.load(path)
    assert len(loaded) == 1
    stored = loaded.get("sunrise")
    assert stored is not None
    assert stored.coordinate == 0.5 + 0j
    assert stored.values[0].min_power == -1
    assert stored.values[0].coefficients == source.values[0].coefficients
    assert stored.abs_error is None

    replacement = source.with_abs_error(1e-12)
    assert source.abs_error is None
    replaced = cache.insert("sunrise", replacement)
    assert replaced is not None
    assert replaced.abs_error is None
    sunrise_entry = cache.get("sunrise")
    assert sunrise_entry is not None and sunrise_entry.abs_error == pytest.approx(1e-12)

    corrupt = tmp_path / "corrupt.cache"
    corrupt.write_bytes(b"not a boundary cache")
    with pytest.raises(ValueError):
        hep.BoundaryCache.load(corrupt)


def test_massless_sunrise_batch_is_ordered_and_deterministic() -> None:
    """Native Rayon batching preserves input order and exact results."""
    rho, epsilon = S("rho", "eps")
    coefficient = (1 - 2 * epsilon) / rho
    system = hep.DifferentialEquationSystem.from_matrix(rho, epsilon, [[coefficient]])
    assert system.dimension == 1
    assert system.basis is None

    source = hep.BoundarySeed(0.5, [series(-1, sunrise_reference(0.5))])
    destinations = [2.0, 5.0, 13.0, 0.125]
    sequential = hep.IntegralEvaluator(
        system, hep.EvaluationOptions(threads=1)
    ).evaluate_many(source, destinations)
    concurrent = hep.IntegralEvaluator(
        system, hep.EvaluationOptions(threads=3)
    ).evaluate_many(source, destinations)

    assert len(sequential) == len(destinations)
    assert len(concurrent) == len(destinations)
    for point, (serial_values, serial_errors), (
        parallel_values,
        parallel_errors,
    ) in zip(destinations, sequential, concurrent):
        assert serial_values[0].coefficients == parallel_values[0].coefficients
        assert serial_errors == parallel_errors
        assert max_error(parallel_values[0], sunrise_reference(point)) < 1e-8


def test_flow_validation_and_upper_prescription() -> None:
    with pytest.raises(ValueError):
        hep.LaurentSeries(0, [])
    with pytest.raises(ValueError):
        hep.LaurentSeries(0, [complex(math.nan, 0.0)])
    with pytest.raises(ValueError):
        hep.EvaluationOptions(series_order=3)
    with pytest.raises(ValueError):
        hep.EvaluationOptions(thresholds="lower")

    rho, epsilon = S("rho", "eps")
    with pytest.raises(ValueError):
        hep.DifferentialEquationSystem.from_matrix(rho, rho, [[1]])
    with pytest.raises(ValueError):
        hep.DifferentialEquationSystem.from_matrix(rho, epsilon, [[1, 2]])

    system = hep.DifferentialEquationSystem.from_matrix(rho, epsilon, [[epsilon / rho]])
    boundary = hep.BoundarySeed(-1.0, [series(0, [1.0, 0.0])])
    straight = hep.EvaluationOptions(threads=1)
    upper = hep.EvaluationOptions(threads=1, thresholds="upper")
    with pytest.raises(ValueError):
        hep.IntegralEvaluator(system, straight).evaluate(boundary, 1.0)
    values, _ = hep.IntegralEvaluator(system, upper).evaluate(boundary, 1.0)
    assert abs(values[0].coefficient(1) - complex(0.0, -PI)) < 1e-13


def test_frobenius_transport_from_a_regular_singular_point() -> None:
    rho, epsilon = S("rho", "eps")
    coefficient = (1 + epsilon) / rho + 1
    system = hep.DifferentialEquationSystem.from_matrix(rho, epsilon, [[coefficient]])
    evaluator = hep.IntegralEvaluator(system)
    boundary = hep.BoundarySeed(0.0, [series(-1, [2.0, 3.0, 7.0])])
    with pytest.raises(ValueError):
        evaluator.evaluate(boundary, 2.0)
    values, _ = evaluator.evaluate_frobenius(boundary, series(0, [1.0, 1.0]), 2.0)
    scale = math.exp(2.0)
    log_two = math.log(2.0)
    expected = [
        4.0 * scale,
        (6.0 + 4.0 * log_two) * scale,
        (14.0 + 6.0 * log_two + 2.0 * log_two * log_two) * scale,
    ]
    assert max_error(values[0], expected) < 1e-12


def test_tadpole_and_factorized_vacuum_seeds() -> None:
    tadpole = hep.tadpole_seed(1.0, 1, 0)
    assert tadpole.min_power == -1
    assert tadpole.coefficient(-1) == pytest.approx(1.0)
    assert tadpole.coefficient(0) == pytest.approx(1.0 - EULER_GAMMA)

    vacuum = hep.factorized_vacuum_seed(1.0, [1, 1], 0)
    first = 1.0 - EULER_GAMMA
    assert vacuum.min_power == -2
    assert vacuum.coefficient(-2) == pytest.approx(1.0)
    assert vacuum.coefficient(-1) == pytest.approx(2.0 * first)
    assert vacuum.coefficient(0) == pytest.approx(
        2.0 * first * first + 1.0 + PI * PI / 6.0
    )


def test_python_facade_exposes_every_flow_name() -> None:
    names = [
        "AuxiliaryMassFlow",
        "BoundaryCache",
        "BoundarySeed",
        "DifferentialEquationSystem",
        "EvaluationOptions",
        "IntegralEvaluator",
        "LaurentSeries",
        "equal_mass_bubble_seed",
        "factorized_vacuum_seed",
        "tadpole_seed",
    ]
    assert all(hasattr(hep, name) for name in names)
