"""Exact branch, gauge, symmetry and tensor-network certificates."""

from __future__ import annotations

from fractions import Fraction
from typing import Literal

import pytest
from symrs import S, amo_optics, ode, pde, tensor


def test_thomas_tree_retains_equilibrium_and_regular_family() -> None:
    ring = ode.DifferentialRing(["x"], ["y"])
    y, slope = (ring.coordinate("y", [n]) for n in (0, 1))
    equation = slope**2 - 4 * y
    tree = ode.rifsimp(ring, [equation])
    assert len(tree.components) == 2
    assert tree.nodes[0][:2] == ("split", slope)
    assert all(c.chain.reduce(equation) == 0 for c in tree.components)
    assert sorted(c.chain.reduce(y) == 0 for c in tree.components) == [False, True]
    assert "Thomas" in tree._repr_html_()


def test_rosenfeld_radical_membership_uses_nonzero_guard() -> None:
    ring = ode.DifferentialRing(["x"], ["u", "v"], ranking="elimination")
    u, v = S("u", "v")
    ideal = ode.rosenfeld_groebner(ring, [v * (v - 1)], [v])
    assert len(ideal.components) == 1
    assert ideal.contains(v - 1) and not ideal.contains(u)
    assert ideal.normal_forms(v - 1) == [0]
    assert "Rosenfeld" in ideal._repr_html_()


def test_symmetric_mixed_jets_obey_the_chart_order() -> None:
    jet = pde.FieldJetSpace(["x", "y", "z", "t"], ["u", "v"], 40)
    mixed = jet.coordinate(1, [10, 4, 3, 5])
    target = jet.coordinate(1, [11, 6, 3, 20])
    assert jet.total_derivative(mixed, [1, 2, 0, 15]) == target
    assert jet.total_derivative(jet.total_derivative(mixed, [0, 2, 0, 15]), [1, 0, 0, 0]) == target
    with pytest.raises(ValueError):
        jet.total_derivative(target, [1, 0, 0, 0])
    assert "Field jet" in jet._repr_html_()


def test_determining_equations_and_polynomial_generators() -> None:
    jet = pde.FieldJetSpace(["x"], ["u"], 2)
    slope = jet.coordinate(0, [1])
    assert jet.divergence([S("u")]) == slope
    system = pde.JetSystem(jet, [(slope, 0)])
    assert system.residuals == [slope]
    point = system.point_determining(["X", "U"], degree=0)
    assert point.functions.fields == list(S("X", "U"))
    assert point.equations and point.basis is not None and len(point.basis) == 2
    for base, vertical in point.basis:
        assert system.invariance_residuals(base, vertical) == [0]
    assert "Determining" in point._repr_html_()
    with pytest.raises(ValueError):
        system.contact_determining("H", ["p"])
    with pytest.raises(ValueError):
        pde.JetSystem(jet, [(slope, slope)])
    free = pde.JetSystem(jet, [(jet.coordinate(0, [2]), 0)])
    contact = free.contact_determining("H", ["p"])
    assert contact.equations and contact.basis is None


def test_super_reduction_removes_subordinate_pole_and_replays_gauge() -> None:
    x = S("x")
    matrix = [[x**-5, 0, 0], [0, 0, x**-3], [0, 0, 0]]
    assert ode.moser_reduce(matrix, x).steps == 0
    result = ode.super_reduce(matrix, x)
    assert result.verify(matrix, x)
    assert result.measure == Fraction(13, 3)
    assert result.reduced[1][2].equals(1 / x)
    assert result.reduced[2][2].equals(-2 / x)
    assert "Moser" in result._repr_html_()
    at_infinity = ode.super_reduce([[0, x**3], [0, 0]], x, "infinity")
    assert (at_infinity.initial_rank, at_infinity.poincare_rank) == (4, 0)
    assert at_infinity.gauge[1][1].equals(x**-4)


def test_covariant_meld_preserves_the_input_support() -> None:
    riemann = tensor.TensorHead.riemann("R")
    terms = [
        tensor.TensorProduct([tensor.TensorFactor(riemann, [tensor.Index.covariant(i) for i in p])])
        for p in ("abcd", "acdb", "adbc")
    ]
    original = tensor.CovariantExpr.from_tensor_sum(tensor.TensorSum([(1, t) for t in terms]))
    assert original.meld().is_zero()
    partial = tensor.CovariantExpr.from_tensor_sum(tensor.TensorSum([(1, terms[1])]))
    # R_acdb and -R_acbd share a support column by pair antisymmetry.
    melded = partial.meld()
    assert len(melded.terms) == 1
    assert melded.canonicalize() == partial.canonicalize()
    assert melded.meld() == melded
    # The third Bianchi column expands under canonicalization, but not under meld.
    third = tensor.CovariantExpr.from_tensor_sum(tensor.TensorSum([(1, terms[2])]))
    assert len(third.canonicalize().terms) == 2
    assert len(third.meld().terms) == 1
    with pytest.raises(ValueError):
        partial.meld(dimension=0)


def test_sequant_wick_tracks_closed_spin_lines_and_normal_blocks() -> None:
    mb = amo_optics.manybody
    network = mb.Network(["occupied", "virtual"], 2)
    blocks: list[list[tuple[Literal["create", "annihilate"], int]]] = [
        [("create", 0), ("annihilate", 1)],
        [("create", 1), ("annihilate", 0)],
    ]
    assert mb.wick(network, blocks) == [(Fraction(1), network)]
    assert mb.wick(network, blocks, reference="restricted_closed_shell") == [(Fraction(2), network)]
    assert mb.wick(network, [[("annihilate", 1), ("create", 1)]]) == []
    assert "SeQuant" in network._repr_html_()


@pytest.mark.parametrize("strategy", ["optimal", "greedy"])
def test_sequant_dense_contraction_shared_edges_and_diagonal(
    strategy: Literal["optimal", "greedy"],
) -> None:
    net = amo_optics.manybody.Network(
        ["occupied", "virtual"], 1, [("A", [0, 1]), ("B", [1, 1]), ("C", [1])]
    )
    cost, tree = net.plan([2, 2], strategy=strategy)
    assert cost > 0 and tree.kind == "contract"
    inputs = [[1, 2, 3, 4], [2, 99, 99, 3], [Fraction(1, 2), 1]]
    assert net.contract([2, 2], inputs, strategy=strategy) == [7, 15]
    with pytest.raises(ValueError, match="length"):
        net.contract([2, 2], [[1], inputs[1], inputs[2]])
