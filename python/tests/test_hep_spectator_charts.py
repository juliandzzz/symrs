"""Exact scalar checks for spectator rationalization before and after a flow cover."""

from __future__ import annotations

import pytest
from symrs import S, hep


def test_moving_quadratic_is_split_without_specializing_the_spectator() -> None:
    y, t, e = S("y", "t", "e")
    original = hep.DifferentialEquationSystem.from_matrix(y, e, [[e / (4 * y**2 + 2 * t * y + t)]])
    canonical = original.canonicalize()

    assert canonical.parameter == "y"
    assert canonical.variable_map is None
    assert set(canonical.spectator_map) == {"t"}
    assert len(canonical.spectator_symbols) == 1
    assert "t" not in canonical.spectator_symbols
    assert len(canonical.residues) == 2
    mapped_t = canonical.spectator_map["t"]
    for pole, residue in canonical.residues.items():
        assert (4 * pole**2 + 2 * mapped_t * pole + mapped_t).equals(0)
        assert ((8 * pole + 2 * mapped_t) * residue[0][0]).equals(1)
    assert canonical.infinity_residue == [[0]]
    with pytest.raises(ValueError, match="non-rational pole"):
        original.singular_points()
    with pytest.raises(ValueError, match="Moser-irreducible"):
        original.substitute({t: 4}).canonicalize()


def test_spectator_chart_after_cover_certifies_both_maps() -> None:
    y, t, e = S("y", "t", "e")
    entry = 1 / (y**2 - 1) + e / (y - 1 + t / 2)
    original = hep.DifferentialEquationSystem.from_matrix(y, e, [[entry]])
    canonical = original.canonicalize()

    x = S(canonical.parameter)
    phi = canonical.variable_map
    assert phi is not None
    assert set(canonical.spectator_map) == {"t"}
    assert len(canonical.residues) == 3
    pulled = entry.subs({y: phi, t: canonical.spectator_map["t"]}) * phi.diff(x)
    transformed = hep.DifferentialEquationSystem.from_matrix(x, e, [[pulled]]).gauge_transform(
        canonical.gauge
    )
    assert transformed.is_epsilon_form()
    assert set(transformed.singular_points()) == set(canonical.residues)
    for pole, residue in canonical.residues.items():
        assert transformed.residue_matrix(pole)[0][0].equals(e * residue[0][0])


def test_incompatible_quadratics_are_not_dropped() -> None:
    y, t, e = S("y", "t", "e")
    original = hep.DifferentialEquationSystem.from_matrix(y, e, [[e / ((y**2 - t) * (y**2 + 1))]])
    with pytest.raises(ValueError, match="non-rational pole"):
        original.canonicalize()
