"""Exact chemistry regressions spanning the native AMO extension boundaries."""

from fractions import Fraction
from importlib import import_module

import pytest
from symrs import E, exp, pi
from symrs.amo_optics import manybody as mb
from symrs.amo_optics import molgraph as mg
from symrs.amo_optics import vibrational as vib


def test_native_namespaces_are_importable():
    for name, namespace in [("manybody", mb), ("molgraph", mg), ("vibrational", vib)]:
        assert import_module(f"symrs.amo_optics.{name}") is namespace


def test_mp2_exact_spin_and_closed_shell_equations():
    spin = mb.mp2_correlation_energy()
    closed = mb.mp2_correlation_energy("restricted_closed_shell")
    assert spin.output_spaces == closed.output_spaces == []
    assert len(spin.terms) == 1
    coefficient, axes, factors = spin.terms[0]
    assert coefficient == Fraction(1, 4)
    assert sorted(axes) == ["occupied", "occupied", "virtual", "virtual"]
    assert sorted(name for name, _ in factors) == [
        "inverse_gap", "spin_interaction", "spin_interaction"
    ]
    assert len(closed.terms) == 2
    assert spin._repr_latex_().startswith("$")
    assert mb.mp2_inverse_gap(2, 3, -1, -2) == Fraction(-1, 8)
    with pytest.raises(ValueError, match="denominator vanishes"):
        mb.mp2_inverse_gap(1, 1, 1, 1)


@pytest.mark.parametrize("reference", ["spin_orbital", "restricted_closed_shell"])
def test_ccsd_and_eom_output_signatures(reference):
    occupied, virtual = "occupied", "virtual"
    cc = mb.derive_ccsd(reference)
    assert cc.energy.output_spaces == []
    assert cc.singles.output_spaces == [virtual, occupied]
    assert cc.doubles.output_spaces == [virtual, virtual, occupied, occupied]
    assert cc.energy.terms and cc.singles.terms and cc.doubles.terms
    assert "CCSD equations" in cc._repr_html_()

    eom = mb.derive_eom_ccsd(reference)
    assert eom.oo.output_spaces == [occupied, occupied]
    assert eom.vv.output_spaces == [virtual, virtual]
    assert eom.ov.output_spaces == [occupied, virtual]
    assert eom.ovov.output_spaces == [occupied, virtual, occupied, virtual]
    parallel = eom.ovov_parallel
    if reference == "restricted_closed_shell":
        assert parallel is not None
        assert parallel.output_spaces == eom.ovov.output_spaces
        assert parallel.terms != eom.ovov.terms
    else:
        assert parallel is None
    assert "EOM-EE-CCSD blocks" in eom._repr_html_()


def test_ccsd_intermediates_and_invalid_reference():
    intermediates = mb.ccsd_intermediates()
    assert intermediates.tau.output_spaces == ["virtual", "virtual", "occupied", "occupied"]
    assert len(intermediates.f_ae.terms) == len(intermediates.f_mi.terms) == 6
    assert intermediates.w_mnij.output_spaces == ["occupied"] * 4
    with pytest.raises(ValueError, match="reference must be"):
        mb.derive_ccsd("unrestricted")  # ty: ignore[invalid-argument-type]


def test_contraction_frontier_retains_both_orbital_scalings():
    equation = mb.TensorEquation(
        ["occupied", "virtual"],
        [(1, ["virtual", "occupied"], [("fock", [0, 2]), ("fock", [2, 3]), ("fock", [3, 1])])],
    )
    (frontier,) = equation.plan_contractions()
    occupied_first = min(frontier, key=lambda plan: plan.flops_at(2, 7))
    virtual_first = min(frontier, key=lambda plan: plan.flops_at(7, 2))
    assert occupied_first.flops[2, 1] == virtual_first.flops[1, 2] == 4
    assert (1, 2) not in occupied_first.flops and (2, 1) not in virtual_first.flops
    assert sum(plan.is_balanced for plan in frontier) == 1
    assert occupied_first.scratch_at(2, 7) == max(
        sum(c * 2**a * 7**b for (a, b), c in polynomial.items())
        for polynomial in occupied_first.peak_scratch
    )
    tree = occupied_first.tree
    assert tree.kind == "contract" and len(tree.children) == 2
    assert tree.kept == [0, 1]
    assert "<" in tree._repr_html_() and "<" in occupied_first._repr_html_()
    with pytest.raises(ValueError, match="exceeding limit"):
        equation.plan_contractions(max_factors=2)


def test_emit_c99_and_rust_mp2_kernels():
    equation = mb.mp2_correlation_energy()
    c99 = equation.generate_c99_kernel("mp2")
    rust = equation.generate_rust_kernel("mp2")
    assert "bool symrs_mp2(" in c99 and "inverse_gap" in c99
    assert "pub fn symrs_mp2(" in rust and "inverse_gap" in rust and "-> Option<()>" in rust
    for emit in [equation.generate_c99_kernel, equation.generate_rust_kernel]:
        with pytest.raises(ValueError, match="ASCII identifier"):
            emit("mp2-invalid")


def test_z_matrix_signed_torsion_round_trips():
    sites = [(0, 0, 0), (2, 0, 0), (2, 1, 0), (2, 0, -3)]
    references = [[], [0], [1, 0], [1, 0, 2]]
    z_matrix = vib.ZMatrix.from_cartesian(sites, references)
    assert [refs for refs, _ in z_matrix.rows] == references
    assert z_matrix.rows[3][1][2] == -pi / 2
    reconstructed = vib.ZMatrix(z_matrix.rows).to_cartesian()
    assert [tuple(x.simplify(full=True).without_conditions() for x in xyz) for xyz in reconstructed] == sites
    assert "<table" in z_matrix._repr_html_()
    with pytest.raises(ValueError):
        vib.ZMatrix([([], []), ([1], [1])])
    with pytest.raises(ValueError):
        vib.InternalCoordinate.bond(0, 0).evaluate(sites)
    assert vib.InternalCoordinate.bond(0, 1).evaluate([(0, 0, 0), ("r", 0, 0)]).conditions


def test_wilson_water_exact_stretch_bend_spectrum():
    coordinate = vib.InternalCoordinate
    sites = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    b = vib.wilson_b([coordinate.bond(0, 1), coordinate.bond(0, 2), coordinate.angle(1, 0, 2)], sites)
    assert b[0] == [-1, 0, 0, 1, 0, 0, 0, 0, 0]
    g = vib.wilson_g(b, [16, 1, 1])
    assert g[0][2] == g[2][0] == Fraction(-1, 16)
    f = [[8, 0, 0], [0, 8, 0], [0, 0, 4]]
    modes = vib.gf_spectrum(f, g, "lambda")
    assert [mode.multiplicity for mode in modes] == [1, 1, 1]
    assert [m.compare_rational(x) for m, x in zip(modes, [8, Fraction(17, 2), 9])] == [0, 0, 0]
    assert vib.gf_mode_eigenvalue(f, g, [1, -1, 0]) == Fraction(17, 2)
    assert "Squared frequency" in modes[0]._repr_html_()
    secular = vib.gf_secular_polynomial(f, g, "lambda")
    assert secular.expand() == E("(lambda - 8) * (lambda - 17/2) * (lambda - 9)").expand()
    with pytest.raises(ValueError):
        vib.gf_mode_eigenvalue(f, g, [1, 1, 0])


def test_wilson_linear_co2_has_two_transverse_modes():
    coordinate = vib.InternalCoordinate
    sites = [(-1, 0, 0), (0, 0, 0), (1, 0, 0)]
    coordinates = [
        coordinate.bond(0, 1), coordinate.bond(1, 2),
        coordinate.linear_bend(0, 1, 2, (0, 1, 0)),
        coordinate.linear_bend(0, 1, 2, (0, 0, 1)),
    ]
    g = vib.wilson_g(vib.wilson_b(coordinates, sites), [16, 12, 16])
    f = [[int(i == j) for j in range(4)] for i in range(4)]
    modes = vib.gf_spectrum(f, g, "lambda")
    assert [mode.multiplicity for mode in modes] == [1, 1, 2]
    expected = [Fraction(1, 16), Fraction(11, 48), Fraction(11, 24)]
    assert [m.compare_rational(x) for m, x in zip(modes, expected)] == [0, 0, 0]
    assert vib.gf_mode_eigenvalue(f, g, [0, 0, 0, 1]) == expected[-1]
    assert coordinate.angle(0, 1, 2).evaluate(sites) == pi
    with pytest.raises(ValueError):
        vib.wilson_b([coordinate.angle(0, 1, 2)], sites)


def test_vpt2_cubic_and_quartic_corrections():
    cubic = vib.Vpt2([2], [([0, 0, 0], 6)])
    energy = cubic.energy([0])
    assert energy.cubic_second_order == Fraction(-11, 128)
    assert energy.quartic_first_order == 0 and not energy.resonances
    assert cubic.constants().chi[0, 0] == Fraction(-15, 64)
    quartic = vib.Vpt2([2, 3], [([0, 0, 0, 0], 24), ([1, 0, 1, 0], 4)])
    assert quartic.constants().chi == {(0, 0): Fraction(3, 8), (0, 1): Fraction(1, 6), (1, 1): 0}
    with pytest.raises(ValueError):
        vib.Vpt2([0], [])


def test_vpt2_fermi_pair_preserves_removed_coupling():
    resonant = vib.Vpt2([4, 2], [([0, 1, 1], 2)])
    with pytest.raises(ValueError, match="exactly degenerate"):
        resonant.energy([1, 0])
    corrected = resonant.energy([1, 0], max_detuning=0)
    (pair,) = corrected.resonances
    assert pair.states == ([0, 2], [1, 0])
    assert pair.absolute_detuning == 0 and pair.coupling_squared == Fraction(1, 64)
    assert "Fermi resonance" in pair._repr_html_()
    near = vib.Vpt2([Fraction(41, 10), 2], [([0, 1, 1], 2)])
    assert not near.energy([1, 0], max_detuning=Fraction(1, 20)).resonances
    (near_pair,) = near.energy([1, 0], max_detuning=Fraction(1, 10)).resonances
    assert near_pair.absolute_detuning == Fraction(1, 10)


def test_tst_tunneling_and_rrkm_exact_boundaries():
    assert vib.eyring_tst(2, 4, 3, 1) == exp(Fraction(-3, 2)) / 2
    assert vib.wigner_correction(2, 1) == Fraction(7, 6)
    with pytest.raises(ValueError, match="positive k_B T"):
        vib.eyring_tst(0, 4, 3, 1)
    barrier = vib.EckartBarrier(3, 1, 1)
    assert barrier.transmission(1) == barrier.transmission(2) == 0
    assert not barrier.transmission(3).is_zero()
    integral = barrier.thermal_integral("kT", "E_incident")
    assert integral.lower_bound == 2 and integral.integrand.conditions
    assert integral._repr_latex_().startswith("$")
    with pytest.raises(ValueError):
        barrier.transmission(-1)

    reactant = vib.beyer_swinehart([1, 2, 2], 6)
    transition = vib.beyer_swinehart([1], 6)
    assert reactant.counts == [1, 1, 3, 3, 6, 6, 10]
    assert reactant.sum_through(2) == 5
    assert vib.rrkm_on_grid(reactant, transition, 4, 2, 3, 2) == Fraction(3, 4)
    assert vib.rrkm_on_grid(reactant, transition, 4, 5, 1, 2) == 0
    assert vib.rrkm_rate(3, 2, 2) == Fraction(3, 4)
    with pytest.raises(ValueError, match="positive reactant state density"):
        vib.rrkm_rate(1, 0, 1)
    with pytest.raises(ValueError):
        vib.beyer_swinehart([0], 4)


def _graph(numbers, edges, order=mg.BondOrder.Single):
    return mg.MolecularGraph([mg.Atom(z) for z in numbers], [mg.Bond(a, b, order) for a, b in edges])


def _ring(n):
    return _graph([6] * n, [(i, (i + 1) % n) for i in range(n)], mg.BondOrder.Aromatic)


def test_benzene_bsgs_and_polya_substitutions():
    benzene = _ring(6)
    report = mg.molecular_symmetry(benzene)
    assert report.group_order == 12 and report.orbits == [list(range(6))]
    assert report.base and report.strong_generators
    for permutation in report.strong_generators:
        assert sorted(permutation) == list(range(6))
        for bond in benzene.bonds:
            a, b = bond.endpoints
            assert benzene.bond_order(permutation[a], permutation[b]) == bond.order
    index = report.cycle_index
    assert index.degree == 6 and index.count_colorings(2) == 13
    assert sum(weight for _, weight in index.terms()) == 1
    assert index.inventory(["h", "x"]) == E("h^6 + h^5*x + 3*h^4*x^2 + 3*h^3*x^3 + 3*h^2*x^4 + h*x^5 + x^6")
    assert "Molecular symmetry" in report._repr_html_()
    assert "<svg" in benzene._repr_svg_()
    restricted = mg.molecular_symmetry(benzene, sites=[0, 1]).cycle_index
    assert restricted.degree == 2 and restricted.count_colorings(2) == 3
    with pytest.raises(ValueError, match="listed more than once"):
        mg.molecular_symmetry(benzene, sites=[0, 0])
    with pytest.raises(ValueError, match="order exceeds"):
        mg.molecular_symmetry(benzene, max_automorphisms=11)


def test_atom_bond_validation_and_labels_break_symmetry():
    atoms = [mg.Atom(6), mg.Atom(6, isotope=13), mg.Atom(6, formal_charge=1)]
    graph = mg.MolecularGraph(atoms, [mg.Bond(0, 1), mg.Bond(1, 2), mg.Bond(2, 0)])
    assert graph.order == 3 and graph.atom(1).isotope == 13 and graph.atom(2).formal_charge == 1
    assert mg.molecular_symmetry(graph).group_order == 1
    with pytest.raises(ValueError, match="mass number"):
        mg.Atom(6, isotope=0)
    with pytest.raises(ValueError, match="multiple bonds"):
        mg.MolecularGraph(atoms, [mg.Bond(0, 1), mg.Bond(1, 0)])
    with pytest.raises(ValueError, match="connected graph"):
        mg.wiener_index(mg.MolecularGraph(atoms, []))


def test_signed_stereochemistry_and_cyclohexane_proper_rotations():
    graph = _graph(
        [6, 6, 6, 6, 17, 17, 1, 1],
        [(0, 1), (1, 2), (2, 3), (1, 4), (2, 5), (1, 6), (2, 7)],
    )
    centers = [
        mg.Stereocenter.tetrahedral(1, [0, 2, 4, 6]),
        mg.Stereocenter.tetrahedral(2, [1, 3, 5, 7]),
    ]
    stereo = mg.stereochemistry(graph, centers)
    reference, inverted = mg.StereoConfiguration.Reference, mg.StereoConfiguration.Inverted
    assert stereo.centers == centers and stereo.count_stereoisomers() == 3
    assert stereo.equivalent([reference, reference], [inverted, inverted])
    assert not stereo.equivalent([reference, inverted], [inverted, reference])
    with pytest.raises(ValueError, match="expected 2"):
        stereo.equivalent([reference], [inverted])
    with pytest.raises(ValueError, match="listed more than once"):
        mg.stereochemistry(graph, [centers[0], centers[0]])

    faces = mg.CyclohexaneFaces()
    assert faces.group_order == 12
    inventory = faces.cycle_index().inventory(["h", "x"])
    assert inventory.diff("x", 2).subs("x", 0).subs("h", 1) == 18
    cis = [int(i in {0, 2}) for i in range(12)]
    trans = [int(i in {0, 3}) for i in range(12)]
    rep = faces.orbit_representative
    assert rep(cis) == rep(faces.mirror(cis))
    assert rep(trans) != rep(faces.mirror(trans)) and rep(trans) != rep(cis)


def test_huckel_energy_matching_and_coulson_orders_on_path():
    path = _graph([6] * 4, [(0, 1), (1, 2), (2, 3)])
    polynomial = E("x^4 - 3*x^2 + 1")
    assert mg.characteristic_polynomial(path) == polynomial
    matching = mg.matching_numbers(path)
    assert matching.coefficients == [1, 3, 1] and matching.hosoya_index == 5
    assert matching.matching_polynomial() == polynomial and mg.wiener_index(path) == 10
    assert matching._repr_latex_().startswith("$")
    with pytest.raises(ValueError, match="induced subgraphs"):
        mg.matching_numbers(path, max_states=0)
    hamiltonian = mg.huckel_hamiltonian(path, "alpha", "beta")
    assert hamiltonian[0] == [E("alpha"), E("beta"), 0, 0]
    guarded = mg.huckel_hamiltonian(path, 0, E(1) / E("t"))
    assert guarded[0][1].conditions and guarded[0][2].conditions == guarded[0][1].conditions
    width = Fraction(1, 10**9)
    spectrum = mg.huckel_spectrum(path, 4, bond_orders=[(0, 1), (1, 2)], enclosure_width=width)
    assert [level.occupation for level in spectrum.levels] == [2, 2, 0, 0]
    assert [level.multiplicity for level in spectrum.levels] == [1, 1, 1, 1]
    assert "Hückel spectrum" in spectrum._repr_html_()
    energy = spectrum.pi_energy_beta_coefficient
    assert len(energy.terms) == 2 and energy._repr_latex_().startswith("$")
    enclosure = energy.enclosure
    assert enclosure is not None and enclosure.width <= width
    assert enclosure.lower > 0 and enclosure.lower**2 < 20 < enclosure.upper**2
    for pair, square in [((0, 1), Fraction(4, 5)), ((1, 2), Fraction(1, 5))]:
        enclosure = spectrum.coulson_bond_orders[pair].enclosure
        assert enclosure is not None and enclosure.width <= width
        assert enclosure.lower > 0 and enclosure.lower**2 < square < enclosure.upper**2


def test_huckel_degenerate_ensemble_and_delocalization():
    spectrum = mg.huckel_spectrum(_ring(4), 3)
    assert [level.occupation for level in spectrum.levels] == [2, Fraction(1, 2), 0]
    assert [level.multiplicity for level in spectrum.levels] == [1, 2, 1]
    assert spectrum.delocalization_beta_coefficient is None
    assert spectrum.pi_energy_beta_coefficient.enclosure is None
    benzene = _ring(6)
    width = Fraction(1, 10**9)
    report = mg.huckel_spectrum(benzene, 6, bond_orders=[(0, 0), (0, 1)], enclosure_width=width)
    delocalization = report.delocalization_beta_coefficient
    assert delocalization is not None and delocalization.constant == -6
    assert delocalization.enclosure is not None and delocalization.enclosure.contains(2)
    for pair, value in [((0, 0), 1), ((0, 1), Fraction(2, 3))]:
        enclosure = report.coulson_bond_orders[pair].enclosure
        assert enclosure is not None and enclosure.contains(value)
    with pytest.raises(ValueError, match="exceed the capacity"):
        mg.huckel_spectrum(benzene, 13)
    with pytest.raises(ValueError, match="nonpositive width"):
        mg.huckel_spectrum(benzene, 6, enclosure_width=0)
    with pytest.raises(ValueError, match="outside a graph"):
        mg.huckel_spectrum(benzene, 6, bond_orders=[(0, 6)])
