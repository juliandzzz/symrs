"""One-direction flow over an exact field of inert kinematic parameters."""

from __future__ import annotations

from fractions import Fraction

import pytest
from symrs import M, S, hep, sqrt


def test_flow_matrices_preserve_native_shape_and_row_order() -> None:
    y, t, e = S("y", "t", "e")
    matrix = M([[1 / y, 0], [0, t / y]])
    original = hep.DifferentialEquationSystem.from_matrix(y, e, matrix)
    assert original.matrix == matrix.to_list()
    assert original.spectator_symbols == ["t"]
    gauge = M([[y, 1], [0, 1]])
    transformed = original.gauge_transform(gauge)
    assert transformed.matrix == original.gauge_transform(gauge.to_list()).matrix
    assert transformed.matrix[0][0] == 0
    assert transformed.matrix[0][1].equals((1 - t) / y**2)
    assert transformed.matrix[1][0] == 0
    multi = hep.MultiParameterDifferentialEquation.from_matrices(
        [y, t], e, [matrix, [[0, 1 / t], [0, 0]]]
    )
    assert multi.project(y).matrix == original.matrix
    assert multi.project(t).matrix == [[0, 1 / t], [0, 0]]
    with pytest.raises(ValueError, match="square"):
        hep.DifferentialEquationSystem.from_matrix(y, e, M([[1, 2]]))
    with pytest.raises(ValueError, match="unsupported rational-function"):
        original.gauge_transform(M([[1, 0], [0, sqrt(y)]]))


def test_spectator_is_not_a_second_direction_or_an_implicit_numeric_value() -> None:
    y, t, e = S("y", "t", "e")
    system = hep.DifferentialEquationSystem.from_matrix(y, e, [[t / y]])
    assert system.spectator_symbols == ["t"]
    assert not system.is_epsilon_form()
    assert system.residue_matrix(0) == [[t]]
    with pytest.raises(ValueError, match="spectator symbol t"):
        system.singular_poles()
    with pytest.raises(ValueError, match="spectator symbol t"):
        hep.IntegralEvaluator(system)
    with pytest.raises(ValueError, match="spectator symbol t"):
        hep.MpIntegralEvaluator(system, 96)

    fixed = system.substitute({t: 2})
    assert fixed.spectator_symbols == []
    assert fixed.singular_poles() == [0j]
    assert system.spectator_symbols == ["t"]
    evaluator = hep.IntegralEvaluator(fixed, hep.EvaluationOptions(epsilon_order=0))
    boundary = hep.BoundarySeed(1, [hep.LaurentSeries(0, [1])])
    values, _ = evaluator.evaluate(boundary, 2)
    assert values[0].coefficient(0) == pytest.approx(4)
    hep.MpIntegralEvaluator(fixed, 96)


def test_moving_poles_survive_gauge_reduction_and_hyperlog_expansion() -> None:
    y, t, e = S("y", "t", "e")
    original = hep.DifferentialEquationSystem.from_matrix(y, e, [[(1 + e * t) / (y - t)]])
    reduced = original.gauge_transform([[y - t]])
    assert reduced.is_epsilon_form()
    assert reduced.singular_points() == [t]
    assert reduced.residue_matrix(t) == [[e * t]]
    assert original.residue_matrix(t) == [[1 + e * t]]
    canonical = original.canonicalize()
    assert canonical.spectator_symbols == ["t"]
    assert canonical.residues == {t: [[t]]}
    assert canonical.infinity_residue == [[-t]]
    assert canonical.dlog_letters() == [y - t]
    assert original.gauge_transform(canonical.gauge).matrix == reduced.matrix
    expansion = canonical.expand_hyperlogs(0, [[1]], 1)
    ((word, coefficient),) = expansion[1][0].terms
    assert list(word.letters) == [t]
    assert coefficient == t


def test_rational_moving_poles_and_repeated_laurent_residues() -> None:
    y, s, t, e = S("y", "s", "t", "e")
    entry = e * t / (s * y - 1) + e / (y - t) + (y + 1) / (y - t) ** 2
    system = hep.DifferentialEquationSystem.from_matrix(y, e, [[entry]])
    assert system.spectator_symbols == ["s", "t"]
    assert set(system.singular_points()) == {1 / s, t}
    assert system.residue_matrix(1 / s)[0][0].equals(e * t / s)
    assert system.residue_matrix(t) == [[1 + e]]
    assert system.residue_matrix(0) == [[0]]
    renamed = system.substitute({"s": t, t: 3})
    assert renamed.spectator_symbols == ["t"]
    assert renamed.substitute({t: Fraction(1, 2)}).singular_poles() == [2 + 0j, 3 + 0j]


def test_finite_recoil_pole_merges_with_a_fixed_pole_on_specialization() -> None:
    y, t, e = S("y", "t", "e")
    # The zeroth component of the third-order velocity operator at epsilon = 0.
    denominator = (t + 2 * y - 2) * (y**2 - 1)
    system = hep.DifferentialEquationSystem.from_matrix(y, e, [[-4 / denominator]])
    assert set(system.singular_points()) == {-1, 1, 1 - t / 2}
    assert system.residue_matrix(1 - t / 2)[0][0].equals(-8 / (t * (t - 4)))
    merged = system.substitute({t: 0})
    assert merged.singular_points() == [-1, 1]
    assert merged.residue_matrix(1) == [[Fraction(1, 2)]]


def test_nontrivial_intertwiner_keeps_spectators_and_removes_regulator_dependence() -> None:
    y, s, t, e = S("y", "s", "t", "e")
    pole = 1 / (y - t)
    system = hep.DifferentialEquationSystem.from_matrix(
        y, e, [[e * t * pole, pole], [0, e * s * pole]]
    )
    assert not system.is_epsilon_form()
    canonical = system.canonicalize()
    assert canonical.spectator_symbols == ["s", "t"]
    transformed = system.gauge_transform(canonical.gauge)
    assert transformed.is_epsilon_form()
    assert transformed.singular_points() == [t]
    residue = transformed.residue_matrix(t)
    assert (residue[0][0] + residue[1][1]).equals(e * (s + t))


def test_projected_and_direct_ibp_flows_agree_before_specialization() -> None:
    y, t, e = S("y", "t", "e")
    family = hep.IntegralFamily.massless_bubble(y - t)
    basis = [[1, 1]]
    direct = hep.DifferentialEquationSystem.from_family(family, basis, y, e, 2, 0)
    full = hep.MultiParameterDifferentialEquation.from_family(family, basis, [y, t], e, 2, 0)
    full.verify_integrability()
    assert full.spectator_symbols == []
    projected = full.project(y)
    assert projected.basis == direct.basis == basis
    assert projected.spectator_symbols == direct.spectator_symbols == ["t"]
    assert projected.matrix == direct.matrix
    assert projected.matrix[0][0].equals(-e / (y - t))
    assert projected.substitute({t: 1}).basis == basis
    with pytest.raises(ValueError, match="unknown flow parameter"):
        full.project(e)


def test_pullback_does_not_capture_spectators_named_like_the_path_coordinate() -> None:
    y, t, e = S("y", "t", "e")
    system = hep.MultiParameterDifferentialEquation.from_matrices([y], e, [[[t]]])
    pulled = system.pullback_segment([1], [1 + 1j])
    assert pulled.parameter != "t"
    assert pulled.spectator_symbols == system.spectator_symbols == ["t"]
    assert pulled.imaginary_matrix == [[t]]
    with pytest.raises(ValueError, match="spectator symbol t"):
        hep.MpIntegralEvaluator(pulled, 96)
    assert pulled.substitute({t: 0}).imaginary_matrix is None
    assert system.substitute({t: 2}).pullback_segment([1], [1 + 1j]).imaginary_matrix == [[2]]


def test_invalid_specialization_and_nonsplit_denominators_are_explicit() -> None:
    y, t, e = S("y", "t", "e")
    system = hep.DifferentialEquationSystem.from_matrix(y, e, [[1 / (t * (y**2 + 1))]])
    for key, value in ((e, 1), (y, 1), (t, y), (t, 0)):
        with pytest.raises(ValueError):
            system.substitute({key: value})
    with pytest.raises(ValueError, match="non-rational pole"):
        system.singular_points()
    with pytest.raises(ValueError, match="depends on the flow"):
        system.residue_matrix(y)
    with pytest.raises(ValueError):
        system.gauge_transform([[0]])
