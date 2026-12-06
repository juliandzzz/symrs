"""Exercise the linear-reduction and fibration APIs through the Python facade."""

from __future__ import annotations

import math

import pytest
import symrs
from symrs import S, hep


def test_linear_reduction_reorders_variables_and_reports_stage_polynomials() -> None:
    x, y = S("x", "y")
    denominator = x + (y + 1) * (y + 2)

    report = hep.find_linear_integration_order([denominator], [y, "x"])

    assert report["reducible"] is True
    assert report["order"] == [x, y]
    assert report["explored_states"] >= 2
    first, second = report["stage_alphabets"]
    assert first == [symrs.polynomial(denominator)]
    second_factors = [factor.to_expr() for factor in second]
    assert y + 1 in second_factors
    assert y + 2 in second_factors


def test_linear_reduction_reports_obstruction_after_a_valid_prefix() -> None:
    x, y, z = S("x", "y", "z")
    quadratic = symrs.polynomial(x**2 + y**2 + 1)

    report = hep.find_linear_integration_order([quadratic, z + 1], [x, y, z])

    assert report["reducible"] is False
    assert report["best_prefix"] == [z]
    assert report["remaining_variables"] == [x, y]
    assert report["obstructing_polynomials"] == [quadratic]


def test_linear_reduction_rejects_duplicate_variables() -> None:
    x = S("x")
    with pytest.raises(ValueError, match="duplicate integration variable x"):
        hep.find_linear_integration_order([x + 1], [x, "x"])


def test_fibration_replaces_a_moving_letter_with_fixed_letters() -> None:
    x = S("x")
    moving = hep.HyperlogWord([-1 - x])

    terms = hep.change_fibration_basis(moving, x, "x")

    assert len(terms) == 2
    for point in (0.125, 0.4):
        reexpanded = 0.0
        for word, coefficient, constants in terms:
            assert not constants
            rational = coefficient.as_rational()
            assert rational is not None
            numerator, denominator = rational
            reexpanded += numerator / denominator * word.evaluate_real(point)
        assert reexpanded == pytest.approx(math.log1p(point / (1 + point)))


def test_fibration_preserves_the_tangential_constant() -> None:
    x = S("x")

    terms = hep.change_fibration_basis(hep.HyperlogWord([0]), 2 * x, x)

    one = symrs.rational(1, 1)
    assert (hep.HyperlogWord(), one, [symrs.func("Log", 2)]) in terms
    assert (hep.HyperlogWord([0]), one, []) in terms


def test_automatic_parametric_integration_finds_a_working_order() -> None:
    x, y, z = S("x", "y", "z")
    integrand = z * (x * z + (y + z) * (y + 2 * z)) ** -2
    variables = [y, x, z]

    with pytest.raises(ValueError):
        hep.integrate_parametric(integrand, variables)
    assert hep.integrate_parametric_auto(integrand, variables) == symrs.func("Log", 2)


def test_graph_reduction_and_period_agree_for_a_massive_bubble() -> None:
    graph = hep.FeynmanGraph.from_edges(2, [(0, 1, 1), (0, 1, 2)], [])

    report = hep.analyze_graph_linear_reducibility(graph)

    assert report["reducible"] is True
    assert report["order"] == [S("x1")]
    assert len(report["stage_alphabets"]) == 1
    assert hep.integrate_graph_period(graph, dimension=2) == symrs.func("Log", 2)
    assert hep.integrate_graph_period(graph) == 1
    with pytest.raises(ValueError, match="positive even dimension"):
        hep.integrate_graph_period(graph, dimension=3)


def test_graph_period_uses_configured_multileg_cut_invariant() -> None:
    graph = hep.FeynmanGraph.from_edges(
        2,
        [(0, 1, 2)],
        [(0, "p1", 0), (0, "p2", 0), (1, "p3", 0), (1, "p4", 0)],
        cut_invariants={("p1", "p2"): -3},
    )

    assert hep.integrate_graph_period(graph) == symrs.rational(1, 5)
