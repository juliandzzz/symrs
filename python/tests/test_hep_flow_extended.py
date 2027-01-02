"""Numerical certificates for resonant, multi-scale and multiprecision flow."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from pathlib import Path

import pytest
from symrs import S, hep


def test_resonant_frobenius_winding_selects_the_log_sheet() -> None:
    x, eps = S("x", "eps")
    system = hep.DifferentialEquationSystem.from_matrix(
        x, eps, [[1 / (2 * x), 1 / x], [0, 1 / (2 * x)]]
    )
    evaluator = hep.IntegralEvaluator(system, hep.EvaluationOptions(epsilon_order=0))
    boundary = hep.BoundarySeed(
        0, [hep.LaurentSeries(0, [0]), hep.LaurentSeries(0, [1])]
    )
    seed = hep.LogFrobeniusSeed(boundary, hep.LaurentSeries(0, [0.5]), winding=-1)

    values, _ = evaluator.evaluate_log_frobenius(seed, -2)

    root = -1j * math.sqrt(2)
    assert abs(values[0].coefficient(0) - root * (math.log(2) - 1j * math.pi)) < 3e-13
    assert abs(values[1].coefficient(0) - root) < 3e-13


def test_two_scale_path_and_pulled_segment_match_the_exact_expansion() -> None:
    x, y, eps = S("x", "y", "eps")
    system = hep.MultiParameterDifferentialEquation.from_matrices(
        [x, y], eps, [[[eps / x]], [[2 * eps / y]]]
    )
    system.verify_integrability()
    start, end = [1, 1], [2, 3]
    path = hep.ParameterPath([start, [2, 1], end])
    assert path.boundaries == [0, 0.5, 1]
    assert path.evaluate(0.75) == [2, 2]

    boundary = [hep.LaurentSeries(0, [1, 0, 0])]
    options = hep.EvaluationOptions(epsilon_order=2)
    along_path, _ = system.evaluate_path(boundary, path, options)
    pulled = system.pullback_segment(start, end)
    along_segment, _ = hep.IntegralEvaluator(pulled, options).evaluate(
        hep.BoundarySeed(0, boundary), 1
    )

    exponent = math.log(2) + 2 * math.log(3)
    for values in (along_path, along_segment):
        assert abs(values[0].coefficient(1) - exponent) < 3e-13
        assert abs(values[0].coefficient(2) - exponent**2 / 2) < 3e-13


def test_two_scale_family_reduces_to_an_integrable_bubble_connection() -> None:
    rho, mass, eps = S("rho", "mass_squared", "eps")
    family = hep.IntegralFamily.equal_mass_bubble(mass, -rho)
    system = hep.MultiParameterDifferentialEquation.from_family(
        family, [[1, 0], [1, 1]], [rho, mass], eps, r_max=2, s_max=1
    )

    assert system.parameters == ["rho", "mass_squared"]
    assert system.dimension == 2
    system.verify_integrability()


def test_two_scale_family_reuses_ibp_cache() -> None:
    rho, mass, eps = S("rho", "mass_squared", "eps")
    family = hep.IntegralFamily.equal_mass_bubble(mass, -rho)
    cache = hep.IbpReductionCache()
    cold = hep.MultiParameterDifferentialEquation.from_family(
        family, [[1, 0], [1, 1]], [rho, mass], eps, r_max=2, s_max=1, cache=cache
    )
    warm = hep.MultiParameterDifferentialEquation.from_family(
        family, [[1, 0], [1, 1]], [rho, mass], eps, r_max=2, s_max=1, cache=cache
    )
    cold.verify_integrability()
    warm.verify_integrability()
    assert cold.cache_stats is not None
    assert warm.cache_stats is not None
    assert warm.cache_stats["hits"] >= 1
    assert warm.cache_stats["misses"] == 0
    assert warm.cache_stats["laporta_targets"] == 0


def test_192_bit_bubble_matches_the_finite_feynman_parameter_coefficient() -> None:
    # The finite term of Gamma(eps) * ∫₀¹ (1 + rho*x*(1-x))**(-eps) dx.
    gamma = Decimal(
        "0.5772156649015328606065120900824024310421593359399235988057672348848677"
    )

    def finite(rho: Decimal) -> Decimal:
        r = (rho / (rho + 4)).sqrt()
        return 2 - gamma - ((1 + r) / (1 - r)).ln() / r

    rho, eps = S("rho", "eps")
    family = hep.IntegralFamily.equal_mass_bubble(1, -rho)
    system = hep.DifferentialEquationSystem.from_family(
        family, [[1, 0], [1, 1]], rho, eps, r_max=2, s_max=1
    )
    options = hep.EvaluationOptions(series_order=120, epsilon_order=0, threads=1)
    evaluator = hep.MpIntegralEvaluator(system, precision_bits=192, options=options)

    with localcontext() as context:
        context.prec = 90
        boundary = hep.MpBoundarySeed(
            "2",
            [
                hep.MpLaurentSeries(-1, ["1", str(1 - gamma)], precision_bits=192),
                hep.MpLaurentSeries(
                    -1, ["1", str(finite(Decimal(2)))], precision_bits=192
                ),
            ],
            precision_bits=192,
        )

        values, estimates = evaluator.evaluate(boundary, "5")

        real, imag = map(Decimal, values[1].coefficient(0))
        assert evaluator.precision_bits == values[1].precision_bits == 192
        assert abs(real - finite(Decimal(5))) + abs(imag) < Decimal("1e-40")
        assert all(Decimal(estimate) >= 0 for estimate in estimates)


def test_mp_cache_preserves_low_bits_through_files_and_bytes(tmp_path: Path) -> None:
    with localcontext() as context:
        context.prec = 220
        exact = 1 + Decimal(2) ** -190
    series = hep.MpLaurentSeries(-1, [(str(exact), "-0.125")], precision_bits=192)
    seed = hep.MpBoundarySeed(("2", "0.25"), [series], precision_bits=192)
    seed = seed.with_abs_error("0.125")
    cache = hep.BoundaryCache()
    cache.insert("bubble", hep.BoundarySeed(2, [hep.LaurentSeries(-1, [1])]))
    assert cache.insert_mp("bubble", seed) is None
    path = tmp_path / "mp-boundary.cashep"

    encoded = cache.to_bytes()
    cache.save(path)

    assert encoded == path.read_bytes()
    assert int.from_bytes(encoded[8:12], "little") == 1
    for restored in (
        hep.BoundaryCache.from_bytes(encoded),
        hep.BoundaryCache.load(path),
    ):
        assert len(restored) == 2
        assert "bubble" in restored
        bubble_seed = restored.get("bubble")
        assert bubble_seed is not None and bubble_seed.values[0].coefficient(-1) == 1
        mp_seed = restored.get_mp("bubble")
        assert mp_seed is not None
        assert mp_seed.precision_bits == 192
        assert mp_seed.coordinate == ("2", "0.25")
        assert mp_seed.abs_error == "0.125"
        assert mp_seed.values[0].coefficient(-1) == (str(exact), "-0.125")
        assert restored.to_bytes() == encoded


def test_mp_input_rejects_nondecimals_and_unbounded_exponents() -> None:
    with pytest.raises(TypeError):
        hep.MpLaurentSeries(0, [0.1], precision_bits=192)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError):
        hep.MpLaurentSeries(0, ["nan"], precision_bits=192)
    with pytest.raises(ValueError, match="exponent is out of range"):
        hep.MpLaurentSeries(0, ["1e9223372036854775807"], precision_bits=192)


def test_mp_input_accepts_exact_rationals_and_fraction_strings() -> None:
    from fractions import Fraction

    s = hep.MpLaurentSeries(0, [Fraction(1, 4), "3/8", (Fraction(1, 2), "-1/4"), 2], 128)
    assert s.coefficients == [("0.25", "0"), ("0.375", "0"), ("0.5", "-0.25"), ("2", "0")]
    seed = hep.MpBoundarySeed(Fraction(3, 2), [s], 128)
    assert seed.coordinate == ("1.5", "0")
