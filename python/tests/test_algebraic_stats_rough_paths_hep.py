"""Exact algebraic statistics, rough paths, and HEP renormalization/elliptic invariants."""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations

import pytest
from symrs import E, Expr, S, Symbol, hep, sde, stats


@pytest.mark.parametrize("columns", [2, 3])
def test_independence_markov_moves_and_likelihood_degree(columns: int) -> None:
    cells = [f"p{i}{j}" for i in range(2) for j in range(columns)]
    design = [[int(cell // columns == row) for cell in range(2 * columns)] for row in range(2)]
    design += [
        [int(cell % columns == col) for cell in range(2 * columns)] for col in range(columns)
    ]
    expected = set()
    model = stats.toric_ideal(design, cells)
    ci = stats.conditional_independence_ideal([2, columns], cells, [([0], [1], [])])
    for i, j in combinations(range(columns), 2):
        move = [0] * (2 * columns)
        move[i] = move[columns + j] = 1
        move[j] = move[columns + i] = -1
        expected.add(tuple(move))
        minor = E(cells[i]) * E(cells[columns + j]) - E(cells[j]) * E(cells[columns + i])
        assert model.contains(minor)
        assert ci.contains(minor)

    assert {tuple(move) for move in stats.markov_basis(design, cells)} == expected
    if columns == 2:
        assert stats.maximum_likelihood_degree(model) == 1


def test_latent_generic_fibers_distinguish_label_swap_and_nonidentifiability() -> None:
    labels = stats.latent_identifiability(
        ["a", "b"], [("mean", "(a+b)/2"), ("pair", "(a^2+b^2)/2")]
    )
    assert (labels.jacobian_rank, labels.fiber_dimension, labels.degree) == (2, 0, 2)
    assert "symrs-card" in labels._repr_html_()
    assert labels._repr_latex_()

    ratio = stats.latent_identifiability(["x", "y"], [("ratio", "x/y")])
    assert (ratio.jacobian_rank, ratio.fiber_dimension, ratio.degree) == (1, 1, None)


def test_path_signature_chen_shuffle_area_and_log_signature() -> None:
    first = sde.PathSignature([(0, 0), (2, 0)], order=3)
    second = sde.PathSignature([(2, 0), (2, 3)], order=3)
    corner = sde.PathSignature([(0, 0), (2, 0), (2, 3)], order=3)

    assert corner.verify_chen(first, second)
    assert not corner.verify_chen(second, first)
    assert corner.verify_shuffle([0], [1])
    assert corner.verify_shuffle([0], [0])
    assert (corner.dimension, corner.order) == (2, 3)
    assert corner.terms()[()] == 1
    assert corner.terms()[(0, 1)] == 6
    assert (1, 0) not in corner.terms()
    assert corner.levy_area(0, 1) == 3
    assert corner.levy_area(1, 0) == -3
    log = corner.log_signature()
    assert log[(0, 1)] == 3
    assert log[(1, 0)] == -3
    assert log[(1, 1, 0)] == Fraction(3, 2)
    assert "Path signature" in corner._repr_html_()
    assert r"\mathbb" in corner._repr_latex_()
    with pytest.raises(ValueError, match="exceeds signature order"):
        corner.verify_shuffle([0, 1], [1, 0])


def test_phi4_2_bphz_wick_counterterms() -> None:
    x = sde.RegularityTree.noise().integrate()
    square = sde.RegularityTree.product([x, x])
    cube = sde.RegularityTree.product([x, x, x])
    unit = sde.RegularityTree.product([])
    bare = [(square, Fraction(3, 2))]
    phi4_2 = sde.RegularityStructure(2, "1/10")

    assert phi4_2.homogeneity(square) == -Fraction(1, 5)
    assert phi4_2.bphz_counterterm(square, bare) == -Fraction(3, 2)
    assert (unit, -Fraction(3, 2)) in phi4_2.renormalize(square, bare)
    assert (x, -Fraction(9, 2)) in phi4_2.renormalize(cube, bare)
    assert sde.RegularityStructure(1, "1/10").bphz_counterterm(square, bare) == 0
    assert sde.RegularityStructure(3, "1/10").homogeneity(square) == -Fraction(6, 5)


def test_feynman_coproduct_groups_overlapping_embeddings() -> None:
    graph = hep.FeynmanGraph.massless_sunrise(E("p2"))
    reduced = [
        (weight, left, right)
        for weight, left, right in hep.feynman_coproduct(graph)
        if left and right
    ]
    [(weight, [(bubble, left_insertions)], [(quotient, right_insertions)])] = reduced
    assert weight == 3
    assert bubble.internal_edge_count() == 2
    assert left_insertions == {}
    assert quotient.has_tadpole()
    assert right_insertions == {0: 0}
    assert {
        tuple(tuple(edges) for edges in forest) for forest in hep.zimmermann_forests(graph)
    } == {
        (),
        ((0, 1),),
        ((0, 2),),
        ((1, 2),),
    }


def test_sunset_requires_declared_kinematic_weight_for_locality() -> None:
    p2 = Symbol("p2")
    sunset = hep.FeynmanGraph.massless_sunrise(p2)

    def bare(factor: hep.FeynmanGraph, _insertions: dict[int, int]) -> dict[int, Expr]:
        if factor.loop_number() == 2:
            return {-1: -p2 / 4}
        if factor.has_tadpole():
            return {}
        return {-1: E(1)}

    _, counterterm, renormalized, diagnostic = hep.graph_minimal_subtraction(
        sunset, bare, weights={p2: 2}
    )
    assert counterterm == {-1: p2 / 4}
    assert renormalized == {}
    assert diagnostic is None
    assert hep.graph_minimal_subtraction(sunset, bare)[3] is not None


def test_feynman_ms_certifies_primitive_and_nested_local_poles() -> None:
    log_ratio = E("log(p2_over_mu2)")
    zeta2 = E("zeta2")
    one = {-1: E(1), 0: 2 - log_ratio, 1: 4 - zeta2 / 2 - 2 * log_ratio + log_ratio**2 / 2}
    bubble = hep.FeynmanGraph.massless_bubble(E("p2"))
    primitive = hep.feynman_coproduct(bubble)
    assert {(weight, len(left), len(right)) for weight, left, right in primitive} == {
        (1, 1, 0),
        (1, 0, 1),
    }
    assert hep.zimmermann_forests(bubble) == [[]]
    _, counterterm, renormalized, diagnostic = hep.graph_minimal_subtraction(bubble, lambda *_: one)
    assert diagnostic is None
    assert counterterm == {-1: E(-1)}
    assert renormalized[0] == 2 - log_ratio

    graph = hep.FeynmanGraph.from_edges(
        3,
        [(0, 1, 0), (0, 1, 0), (0, 2, 0), (1, 2, 0)],
        [(0, "p0", 0), (1, "p1", 0), (2, "p2", 0), (2, "p3", 0)],
    )
    two = {
        -2: E("1/2"),
        -1: E("5/2") - log_ratio,
        0: E("19/2") - zeta2 / 2 - 5 * log_ratio + log_ratio**2,
    }
    insertions_seen: list[dict[int, int]] = []

    def bare(factor: hep.FeynmanGraph, insertions: dict[int, int]) -> dict[int, Expr]:
        insertions_seen.append(insertions)
        return two if factor.loop_number() == 2 else one

    assert hep.zimmermann_forests(graph) == [[], [[0, 1]]]
    preparation, counterterm, renormalized, diagnostic = hep.graph_minimal_subtraction(graph, bare)
    assert {0: 0} in insertions_seen
    assert diagnostic is None
    assert preparation[-1] == E("1/2")
    assert counterterm == {-2: E("1/2"), -1: E("-1/2")}
    assert set(renormalized) == {0}
    assert (renormalized[0] - (E("11/2") - 3 * log_ratio + log_ratio**2 / 2)).expand().is_zero()

    _, _, _, nonlocal_pole = hep.graph_minimal_subtraction(bubble, lambda *_: {-1: log_ratio})
    assert nonlocal_pole is not None


def test_equal_mass_sunrise_picard_fuchs_and_abel_wronskian() -> None:
    s, eps, r = S("s", "epsilon", "r")
    sunrise = hep.EqualMassSunrise(s, eps)
    operator = sunrise.at_epsilon(0)
    a0, a1, a2 = operator.coefficients
    assert (a0 - (s - 3)).expand().is_zero()
    assert (a1 - (3 * s**2 - 20 * s + 9)).expand().is_zero()
    assert (a2 - s * (s - 1) * (s - 9)).expand().is_zero()
    assert sunrise.normalized_source == -6
    basis = operator.frobenius(0, 4)
    assert basis.is_logarithmic
    assert basis.first.coefficients == [
        1,
        Fraction(1, 3),
        Fraction(5, 27),
        Fraction(31, 243),
        Fraction(71, 729),
    ]
    assert basis.second.coefficients[:2] == [0, Fraction(4, 9)]
    assert operator.frobenius(None, 3).first.exponent == 1

    cut = hep.EqualMassSunrise.periods_d2(r)
    w = cut.wronskian_over_pi()
    _, p, _ = cut.operator().coefficients
    assert (w + 3 / (r * (r**2 - 1) * (r**2 - 9))).cancel(conditions=False).is_zero()
    assert (w.diff(r) + p * w).cancel(conditions=False).is_zero()
    assert cut.complete_periods()[0] != cut.complete_periods()[1]


def test_quartic_family_has_exact_cross_ratio_and_nonconstant_periods() -> None:
    s = Symbol("s")
    periods = hep.QuarticPeriods(s, [-2, 0, s, s**2 + 1])
    assert periods.parameter.subs(s, 2) == E("7/10")
    assert periods.radicand.subs(s, 2) == E(20)
    assert periods.wronskian_over_pi().subs(s, 2) == E("-1/280")
