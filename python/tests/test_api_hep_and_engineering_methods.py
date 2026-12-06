"""Exercise the owning systems and HEP methods and their legacy entry points."""

from __future__ import annotations

from math import log

import pytest
from symrs import E, Expr, S, dsp, func, hep, stats


def test_distribution_entropy_matches_shannon_entropy_and_free_function() -> None:
    distribution = stats.Distribution.bernoulli("1/2")

    entropy = distribution.entropy()

    assert entropy.eval_f64({}) == pytest.approx(log(2))
    assert entropy == stats.entropy(distribution)


def test_distribution_kl_divergence_uses_receiver_as_first_law() -> None:
    distribution = stats.Distribution.normal(0, 1)
    reference = stats.Distribution.normal(0, 4)

    divergence = distribution.kl_divergence(reference=reference)

    assert divergence.eval_f64({}) == pytest.approx((1 / 4 - 1 + log(4)) / 2)
    assert divergence == stats.kl_divergence(distribution, reference)


def test_distribution_kl_divergence_rejects_an_unsupported_pair() -> None:
    distribution = stats.Distribution.normal(0, 1)
    reference = stats.Distribution.bernoulli("1/2")

    with pytest.raises(ValueError, match="KL divergence is not supported"):
        distribution.kl_divergence(reference)


def test_distribution_fisher_information_preserves_parameter_order() -> None:
    distribution = stats.Distribution.normal(0, 2)

    information = distribution.fisher_information()

    assert information == [[E("1/2"), E(0)], [E(0), E("1/8")]]
    assert information == stats.fisher_information(distribution)


def test_causal_sequence_z_transform_defaults_to_z() -> None:
    sequence = dsp.CausalSequence.geometric("1/2")

    transform = sequence.z_transform()

    assert transform.expression.eval_f64({"z": 2}) == pytest.approx(4 / 3)
    assert transform.roc_radius == E("1/2")
    legacy = dsp.z_transform(sequence)
    assert transform.expression == legacy.expression
    assert transform.roc_radius == legacy.roc_radius


@pytest.mark.parametrize("variable", ["w", S("w")])
def test_causal_sequence_z_transform_accepts_a_custom_variable(variable: str | Expr) -> None:
    sequence = dsp.CausalSequence.delta(2)

    transform = sequence.z_transform(variable=variable)

    assert transform.expression == S("w") ** -2
    assert transform.expression == dsp.z_transform(sequence, variable=variable).expression


def test_feynman_graph_linear_reducibility_reports_a_working_order() -> None:
    graph = hep.FeynmanGraph.from_edges(2, [(0, 1, 1), (0, 1, 2)], [])

    report = graph.linear_reducibility()

    assert report["reducible"] is True
    assert report["order"] == [S("x1")]
    assert len(report["stage_alphabets"]) == 1
    assert report == hep.analyze_graph_linear_reducibility(graph)


def test_feynman_graph_linear_reducibility_preserves_obstruction_details() -> None:
    graph = hep.FeynmanGraph.massive_sunrise(s=-1, mass_sq=1)

    report = graph.linear_reducibility()

    assert report["reducible"] is False
    assert report["remaining_variables"] == list(S("x1", "x2"))
    assert len(report["obstructing_polynomials"]) == 1
    assert report == hep.analyze_graph_linear_reducibility(graph)


def test_feynman_graph_integrate_period_respects_dimension() -> None:
    graph = hep.FeynmanGraph.from_edges(2, [(0, 1, 1), (0, 1, 2)], [])

    assert graph.integrate_period() == E(1)
    period = graph.integrate_period(dimension=2, check_divergences=False)
    assert period == func("Log", 2)
    assert period == hep.integrate_graph_period(graph, dimension=2, check_divergences=False)


def test_feynman_graph_integrate_period_uses_configured_cut_invariants() -> None:
    graph = hep.FeynmanGraph.from_edges(
        2,
        [(0, 1, 2)],
        [(0, "p1", 0), (0, "p2", 0), (1, "p3", 0), (1, "p4", 0)],
        cut_invariants={("p1", "p2"): -3},
    )

    assert graph.integrate_period() == E("1/5")


def test_feynman_graph_integrate_period_rejects_odd_dimension() -> None:
    graph = hep.FeynmanGraph.from_edges(2, [(0, 1, 1), (0, 1, 2)], [])

    with pytest.raises(ValueError, match="positive even dimension"):
        graph.integrate_period(dimension=3)