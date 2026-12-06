"""End-to-end tests for the condensed-matter physics bindings."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from fractions import Fraction
from importlib import import_module
from math import cos, sin, tau

import pytest
from symrs import I, Symbol, func, parse, symbols
from symrs.condmat import kp, lattice, response, symmetry, topology


def test_condmat_namespaces_are_importable() -> None:
    for domain, module in (
        ("symmetry", symmetry),
        ("kp", kp),
        ("topology", topology),
        ("response", response),
        ("lattice", lattice),
    ):
        assert import_module(f"symrs.condmat.{domain}") is module


def test_crystallographic_catalog_closes_all_32_classes() -> None:
    classes = symmetry.CrystalPointGroup.all()
    assert len({point_class.symbol for point_class in classes}) == 32
    assert [point_class.symbol for point_class in classes] == symmetry.CrystalPointGroup.symbols()
    assert [len(point_class.group()) for point_class in classes] == [
        1,
        2,
        2,
        2,
        4,
        4,
        4,
        8,
        4,
        4,
        8,
        8,
        8,
        8,
        16,
        3,
        6,
        6,
        6,
        12,
        6,
        6,
        12,
        12,
        12,
        12,
        24,
        12,
        24,
        24,
        24,
        48,
    ]
    assert symmetry.CrystalPointGroup.from_symbol("4mm") == symmetry.CrystalPointGroup.C4v
    with pytest.raises(ValueError):
        symmetry.CrystalPointGroup.from_symbol("invalid")


def test_large_lattice_rotation_and_spin_lift_remain_exact() -> None:
    shift = 1 << 180
    entries = [[-1, 0, shift], [0, -1, 0], [0, 0, 1]]
    rotation = symmetry.Rotation(entries)
    assert rotation.matrix == entries
    assert rotation.is_proper
    assert rotation.order == 2
    assert rotation.inverse() == rotation
    assert rotation.multiply(rotation) == symmetry.Rotation.identity()
    point_group = symmetry.PointGroup([rotation])
    assert rotation in point_group.rotations
    cover = symmetry.SpinDoubleCover(point_group)
    signed = cover.quaternion_signed_squares(rotation, symmetry.SpinSign.Positive)
    assert signed is not None
    assert signed[0] == 0
    assert sum(map(abs, signed)) == 1
    assert cover.product_sign(rotation, rotation) == symmetry.SpinSign.Negative
    with pytest.raises(ValueError, match="determinant"):
        symmetry.Rotation([[2, 0, 0], [0, 1, 0], [0, 0, 1]])


def test_seitz_carries_and_primitive_translation_constraint() -> None:
    a = symmetry.Seitz(
        symmetry.Rotation([[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
        (Fraction(1, 8), 0, "-1/4"),
        antiunitary=True,
    )
    b = symmetry.Seitz(symmetry.Rotation.identity(), (0, "1/4", "1/2"), True)
    product, carry = a.multiply_with_carry(b)
    assert a.translation == (Fraction(1, 8), 0, Fraction(3, 4))
    assert product.translation == (Fraction(7, 8), 0, Fraction(1, 4))
    assert carry == (-1, 0, 1)
    assert not product.is_antiunitary
    assert a.multiply(a.inverse()) == symmetry.Seitz.identity()
    assert b.act_on_momentum(("1/3", 0, 0)) == (Fraction(-1, 3), 0, 0)

    unitary = symmetry.Seitz(symmetry.Rotation.identity(), ("1/2", 0, 0))
    with pytest.raises(ValueError, match="primitive"):
        symmetry.MagneticGroup([unitary])
    with pytest.raises(TypeError):
        symmetry.Seitz(symmetry.Rotation.identity(), ("x", 0, 0))


def test_glides_and_time_reversal_certify_fourfold_sticking_at_x() -> None:
    boundary = (Fraction(1, 2), 0, 0)
    my = symmetry.Rotation([[1, 0, 0], [0, -1, 0], [0, 0, 1]])
    mz = symmetry.Rotation([[1, 0, 0], [0, 1, 0], [0, 0, -1]])
    glide_y = symmetry.Seitz(my, boundary)
    glide_z = symmetry.Seitz(mz, boundary)
    theta = symmetry.Seitz(symmetry.Rotation.identity(), (0, 0, 0), antiunitary=True)
    assert isinstance(glide_y.spatial_kind(), symmetry.SpatialKind.Glide)
    c2 = symmetry.CrystalPointGroup.C2.generators()[0]
    screw = symmetry.Seitz(c2, (Fraction(2, 11), Fraction(1, 3), Fraction(1, 2))).spatial_kind()
    assert isinstance(screw, symmetry.SpatialKind.Screw)
    assert screw.order == 2

    group = symmetry.MagneticGroup([glide_y, glide_z, theta])
    assert len(group) == 8
    assert len(group.point_group) == 4
    assert theta in group.operations
    little = symmetry.ProjectiveLittleGroup(group, boundary, symmetry.Spin.Half)
    assert little.momentum == boundary
    representatives = little.representatives
    a, b, t = (representatives.index(op) for op in (glide_y, glide_z, theta))
    assert little.verify_twisted_cocycle()
    assert little.certifies_anticommuting_pair(a, b)
    assert little.certifies_kramers(t)
    assert little.certifies_fourfold_sticking(a, b, t)
    assert little.multiply(a, a) == (0, 0)
    assert little.multiply(t, t) == (0, Fraction(1, 2))
    assert little.multiply(len(representatives), 0) is None
    spinless = symmetry.ProjectiveLittleGroup(group, boundary, symmetry.Spin.Spinless)
    assert not spinless.certifies_fourfold_sticking(a, b, t)


def test_inversion_and_rotation_symmetry_indicators() -> None:
    even, odd = symmetry.Parity.Even, symmetry.Parity.Odd
    assert symmetry.fu_kane_2d([[odd, even], [even, even], [odd, odd], [even, even]]) == 1
    parities = [[even], [odd], [even], [even], [even], [even], [even], [odd]]
    assert symmetry.fu_kane_3d(parities) == (0, 0, 1, 1)
    with pytest.raises(ValueError):
        symmetry.fu_kane_2d([[], [even], [even], [even]])

    labels = symmetry.RotationEigenvalues
    assert labels.c2([[0], [0], [0], [0]]).chern_residue(spinful=True) == 0
    assert labels.c3([[0], [0], [0]]).chern_residue(spinful=True) == 0
    assert labels.c6([[0], [1], [1]]).chern_residue(spinful=False) == 5
    with pytest.raises(ValueError):
        labels.c4([[0], [0], [2]]).chern_residue(spinful=False)


def test_band_compatibility_is_weaker_than_the_supplied_ebr_witness() -> None:
    table = symmetry.CompatibilityTable(3, [[1, 1, -1]], [[1, 1, 2]])
    assert table.is_compatible([2, 0, 2])
    assert not table.is_compatible([2, 0, 1])
    assert table.verifies_decomposition([1, 1, 2], [1])
    assert not table.verifies_decomposition([2, 0, 2], [1])
    with pytest.raises(ValueError):
        table.is_compatible([2, 0])


def test_surface_symmetry_distinguishes_rashba_and_dresselhaus() -> None:
    c4v = kp.surface_spin_orbit_generators(kp.SurfaceSymmetry.C4v)
    c2v = kp.surface_spin_orbit_generators(kp.SurfaceSymmetry.C2v)
    assert len(kp.invariant_basis(2, 2, 1, c4v)) == 2  # scalar shift, Rashba
    assert len(kp.invariant_basis(2, 2, 1, c2v)) == 3  # also Dresselhaus

    rashba = kp.Hamiltonian(2, 2, {(1, 0): [[0, (0, 1)], [(0, -1), 0]], (0, 1): [[0, 1], [1, 0]]})
    dresselhaus = kp.Hamiltonian(
        2, 2, {(1, 0): [[0, 1], [1, 0]], (0, 1): [[0, (0, 1)], [(0, -1), 0]]}
    )
    assert all(rashba.is_covariant_under(g) for g in c4v + c2v)
    assert all(dresselhaus.is_covariant_under(g) for g in c2v)
    assert not all(dresselhaus.is_covariant_under(g) for g in c4v)


@pytest.mark.parametrize(
    ("generators", "dimension", "bands", "ranks"),
    [
        (kp.bhz_generators, 2, 4, {0: 2, 1: 1, 2: 2}),
        (kp.kane_mele_generators, 2, 8, {0: 2, 1: 1, 2: 3}),
        (kp.bi2se3_generators, 3, 4, {0: 2, 1: 2, 2: 4}),
        (kp.luttinger_generators, 3, 4, {0: 1, 2: 3}),
    ],
)
def test_standard_kp_models_have_the_expected_homogeneous_ranks(
    generators: Callable[[], list[kp.SymmetryConstraint]],
    dimension: int,
    bands: int,
    ranks: dict[int, int],
) -> None:
    constraints = generators()
    basis = kp.invariant_basis(dimension, bands, 2, constraints)
    degrees: Counter[int] = Counter()
    for h in basis:
        terms = {sum(powers) for powers in h.terms}
        assert len(terms) == 1
        degrees[terms.pop()] += 1
        assert all(h.is_covariant_under(sym) for sym in constraints)
    assert degrees == ranks


def test_exact_kp_hamiltonian_evaluation_and_coercion() -> None:
    constant = parse("1")
    h = kp.Hamiltonian(1, 2, {(1,): [["1/2", (0, constant)], [(0, -1), Fraction(1, 2)]]})
    result = h.evaluate([Fraction(1, 3)])
    assert result == [
        [(Fraction(1, 6), 0), (0, Fraction(1, 3))],
        [(0, Fraction(-1, 3)), (Fraction(1, 6), 0)],
    ]
    assert isinstance(result[0][0][0], Fraction)
    assert kp.Hamiltonian(1, 2, h.terms) == h


def test_kp_constraints_prevent_invalid_inputs() -> None:
    constraint = kp.SymmetryConstraint(kp.SymmetryKind.Unitary, [[-1]], [[1]])
    basis = kp.invariant_basis(1, 1, 4, [constraint])
    assert [next(iter(h.terms)) for h in basis] == [(0,), (2,), (4,)]
    with pytest.raises(ValueError, match="nonsingular"):
        kp.SymmetryConstraint(kp.SymmetryKind.Unitary, [[0]], [[1]])
    with pytest.raises(ValueError, match="not Hermitian"):
        kp.Hamiltonian(1, 2, {(1,): [[0, 1], [0, 0]]})
    with pytest.raises(ValueError, match="momentum coordinates"):
        basis[0].evaluate([0, 0])
    with pytest.raises(TypeError, match="exact rational constant"):
        basis[0].evaluate(["k"])


def test_hall_and_kubo_conventions_and_berry_dipole() -> None:
    k, f = symbols("k", "f")
    assert response.tknn_conductivity(-2, "3", Fraction(4)) == Fraction(-9, 2)
    assert response.kubo_curvature((1, 0), (0, 1), 2) == Fraction(-1, 2)
    assert response.berry_dipole_density(k * k, f, "k") == 2 * k * f
    with pytest.raises(ValueError):
        response.kubo_curvature((1, 0), (0, 1), 0)


def test_optical_shift_and_injection_and_dark_transition() -> None:
    v = Symbol("v")
    a = response.OpticalTransition.from_local_data((2, 1), (3, -4), 5)
    b = response.OpticalTransition.from_local_data((-1, 2), (0, 0), 5)
    assert a.shift_weight() == 36
    assert a.shift_vector() == Fraction(36, 5)
    assert a.mixed_shift(a) == a.shift_weight()
    assert a.mixed_shift(b) == 1
    assert a.injection_kernel(b, v) == (0, 5 * v)

    dark = response.OpticalTransition.from_local_data((0, 0), (1, 0), 2)
    assert dark.shift_weight().is_zero()
    with pytest.raises(ValueError):
        dark.shift_vector()


def test_optical_eigenstate_and_resonance_inputs() -> None:
    k, energy, photon = symbols("k", "energy", "photon")
    transition = response.OpticalTransition.from_eigenstates(
        [("-sin(k)", 0), ("cos(k)", 0)],
        [("cos(k)", 0), ("sin(k)", 0)],
        k,
        "k",
    )
    assert transition.shift_weight().is_zero()
    assert response.resonant_integrand(2, Fraction(1, 2), energy, photon) == (
        func("DiracDelta", energy - photon)
    )
    with pytest.raises(ValueError, match="dimension"):
        response.OpticalTransition.from_eigenstates([], [(1, 0)], "k", "k")


def test_bdg_canonical_particle_hole_relation() -> None:
    pair = response.BdgPair.from_blocks([[2]], [[3]], [[(0, Fraction(1, 2))]])
    at_k, at_minus_k = pair.matrices
    assert at_k == [[(2, 0), (0, Fraction(1, 2))], [(0, Fraction(-1, 2)), (-3, 0)]]
    assert at_minus_k == [[(3, 0), (0, Fraction(-1, 2))], [(0, Fraction(1, 2)), (-2, 0)]]
    assert response.BdgPair.from_nambu(at_k, at_minus_k) == pair
    with pytest.raises(ValueError, match="particle-hole symmetry"):
        response.BdgPair.from_nambu(at_k, at_k)
    with pytest.raises(ValueError, match="odd"):
        response.BdgPair.from_nambu([[1]], [[-1]])


def test_exact_chern_changes_sign_under_complex_conjugation() -> None:
    frames: list[list[list[int | tuple[int, int]]]] = [[[1, 0]] for _ in range(25)]
    frames[12] = [[0, 1]]
    for site, phase in [(13, 1), (17, (0, 1)), (11, -1), (7, (0, -1))]:
        frames[site] = [[1, phase]]
    assert topology.exact_chern_number((5, 5), frames) == 1
    frames[17], frames[7] = frames[7], frames[17]
    assert topology.exact_chern_number((5, 5), frames) == -1

    with pytest.raises(ValueError):
        topology.exact_chern_number((2, 2), [[[1, 1]], [[1, -1]]] * 2)


def test_exact_fu_kane_mele_verifies_kramers_boundary_gauge() -> None:
    line: list[list[int | tuple[int, int]]] = [[1, 0] for _ in range(36)]
    line[9] = [0, 1]
    for site, phase in [(10, 1), (15, (0, 1)), (8, -1), (3, (0, -1))]:
        line[site][1] = phase

    frames: list[list[list[int | tuple[int, int]]]] = []
    for site in range(24):
        y, x = divmod(site, 6)
        a, b = line[site]
        c, d = line[(-y % 6) * 6 + (-x % 6)]
        conj_d = (d[0], -d[1]) if isinstance(d, tuple) else d
        frames.append([[a, b, 0, 0], [0, 0, c, conj_d]])
    sewing = [[0, 0, -1, 0], [0, 0, 0, -1], [1, 0, 0, 0], [0, 1, 0, 0]]
    assert topology.exact_fu_kane_mele((6, 4), frames, sewing) == 1
    frames[0][1] = [0, 0, -1, 0]
    with pytest.raises(ValueError):
        topology.exact_fu_kane_mele((6, 4), frames, sewing)


def test_ssh_and_polygon_winding_require_an_open_gap() -> None:
    assert topology.ssh_winding(Fraction(1, 2), (0, 1)) == 1
    assert topology.ssh_winding(2, "1/2") == 0
    with pytest.raises(ValueError):
        topology.ssh_winding(1, (0, 1))

    polygon = [1, (0, 1), -1, (0, -1)]
    assert topology.polygon_winding(polygon) == 1
    assert topology.polygon_winding(polygon[::-1]) == -1
    with pytest.raises(ValueError):
        topology.polygon_winding([1, -1, (0, 1)])


def test_quantum_geometry_of_massive_dirac_cone() -> None:
    x, y = symbols("x", "y")
    h = topology.TwoBand(8 * x, "2*x", 3 * y, 2)
    point = {x: 0, y: 0}
    minus, plus = h.energies()
    assert (minus.subs(point).without_conditions(), plus.subs(point).without_conditions()) == (
        -2,
        2,
    )
    q = h.geometry(topology.Band.Plus, x, "y")
    opposite = h.geometry(topology.Band.Minus, "x", y)
    assert q.curvature.subs(point).without_conditions() == Fraction(-3, 4)
    assert opposite.curvature == -q.curvature
    assert tuple(g.subs(point).without_conditions() for g in q.metric) == (
        Fraction(1, 4),
        0,
        Fraction(9, 16),
    )
    assert q.off_diagonal().subs(point).without_conditions() == Fraction(3, 8) * I
    assert q.trace_bound_squares()[0].subs(point).without_conditions() == Fraction(-5, 16)
    with pytest.raises(ValueError):
        topology.TwoBand(1, 0, 0, 0).geometry(topology.Band.Plus, x, y)


def test_symbolic_fourier_hamiltonian_pairs_hoppings_with_conjugates() -> None:
    hop = topology.Hopping((0, 1), [0], (1, 3))
    h = topology.fourier_hamiltonian([0, 2], [hop], ["k"])
    assert h == [[0, 1 + 3 * I], [1 - 3 * I, 2]]
    with pytest.raises(ValueError):
        topology.fourier_hamiltonian([0, 2], [hop], ["kx", "ky"])


def test_numeric_bloch_eigensystem_rejects_nonhermitian_entries() -> None:
    h = topology.BlochHamiltonian([[0, -1j], [1j, 0]])
    eigensystem = h.eigensystem()
    assert eigensystem.energies == pytest.approx([-1, 1])
    eigenvector = eigensystem.eigenvector(0)
    assert eigenvector is not None
    u, v = eigenvector
    assert -1j * v == pytest.approx(-u)
    assert 1j * u == pytest.approx(-v)
    assert abs(u) ** 2 + abs(v) ** 2 == pytest.approx(1)
    assert eigensystem.eigenvector(2) is None
    with pytest.raises(ValueError, match="Hermitian"):
        topology.BlochHamiltonian([[0, 1], [0, 0]])


def test_sampled_qwz_chern_and_wilson_winding() -> None:
    nx, ny = 16, 24
    mesh = [
        _pauli(sin(x), sin(y), -1 + cos(x) + cos(y))
        for y in (tau * j / ny for j in range(ny))
        for x in (tau * i / nx for i in range(nx))
    ]
    hamiltonians = [topology.BlochHamiltonian(entries) for entries in mesh]
    occupied = topology.OccupiedBands.sample((nx, ny), 1, hamiltonians)
    assert occupied.chern_number() == 1
    centers = [row[0] for row in occupied.wilson_x()]
    assert len(centers) == ny
    changes = [following - a for a, following in zip(centers, centers[1:] + centers[:1])]
    winding = sum(change - round(change) for change in changes)
    assert winding == pytest.approx(-1)
    with pytest.raises(ValueError):
        topology.OccupiedBands.sample((nx, ny), 1, hamiltonians[:-1])


def test_sampled_bhz_z2_detects_band_inversion() -> None:
    nx, ny = 17, 18
    mesh = []
    for y in (tau * j / ny for j in range(ny)):
        for x in (tau * i / nx for i in range(nx)):
            dz = 2 - 2 * (2 - cos(x) - cos(y))
            up = _pauli(sin(x), sin(y), dz)
            down = _pauli(-sin(x), -sin(y), dz)
            mesh.append(
                [[*row, 0, 0] for row in up]
                + [[0, 0, *(value.conjugate() for value in row)] for row in down]
            )
    hamiltonians = [topology.BlochHamiltonian(entries) for entries in mesh]
    assert (
        topology.verify_spin_conserved_z2((nx, ny), 1, hamiltonians) == topology.Z2Index.Nontrivial
    )
    mesh[0][0][2] = mesh[0][2][0] = 0.1
    hamiltonians[0] = topology.BlochHamiltonian(mesh[0])
    with pytest.raises(ValueError):
        topology.verify_spin_conserved_z2((nx, ny), 1, hamiltonians)


def test_hubbard_dimer_singlet_energy_through_fourth_order() -> None:
    dimer = lattice.half_filled_hubbard(2, [(1, 0, Fraction(-3, 2))])
    order = lattice.HubbardOrder
    assert dimer.dimension == 4
    assert dimer.matrix_element(order.Second, 1, 1) == Fraction(-9, 2)
    assert dimer.matrix_element(order.Fourth, 1, 1) == Fraction(81, 2)
    assert dimer.column(order.Second, 1) == [(1, Fraction(-9, 2)), (2, Fraction(9, 2))]
    assert dimer.column(order.Third, 1) == []
    assert dimer.column(order.Second, 4) is None
    assert dimer.matrix_element(order.Fourth, 4, 0) is None
    with pytest.raises(ValueError):
        lattice.half_filled_hubbard(2, [(0, 1, 1), (1, 0, 1)])
    with pytest.raises(TypeError):
        lattice.half_filled_hubbard(2, [(0, 1, "w")])


def test_kitaev_pfaffians_and_majorana_edge_residuals() -> None:
    phase = lattice.KitaevPhase
    chain = lattice.KitaevChain(2, "1", Fraction(1))
    assert chain.bulk_pfaffians() == (-5, 3)
    assert chain.bulk_phase() == phase.Topological
    assert lattice.KitaevChain(2, 1, 4).bulk_phase() == phase.Gapless
    trivial = lattice.KitaevChain(2, 1, 5)
    assert trivial.bulk_phase() == phase.Trivial
    with pytest.raises(ValueError):
        trivial.edge_modes(3)
    modes = lattice.KitaevChain(1, 1, 0).edge_modes(4)
    left, right = modes.vectors()
    assert left == [(1, 0), (0, 0), (0, 0), (0, 0)]
    assert right == [(0, 0), (0, 0), (0, 0), (0, 1)]
    assert modes.residual_squared() == 0
    assert lattice.KitaevChain(1, 1, 1).edge_modes(4).residual_squared() == Fraction(1, 85)


def test_kitaev_honeycomb_flux_free_energy_retains_the_relative_phase() -> None:
    model = lattice.KitaevHoneycomb(2, -1, 3)
    phase_x = (Fraction(3, 5), Fraction(4, 5))
    assert model.flux_free_energy_squared_at_phases(phase_x, (0, -1)) == Fraction(488, 5)
    with pytest.raises(ValueError):
        model.flux_free_energy_squared_at_phases(phase_x, 2)
    lower, upper = model.flux_free_spectrum("qx", "qy")
    assert lower == -upper


def test_mps_mpo_transfer_preserves_nonhermitian_index_order() -> None:
    state = lattice.UniformMps([[[1]], [[I]]])
    site = lattice.MpoSite([[[[0, 1], [0, 0]]]])
    assert state.transfer_matrix() == [[2]]
    assert state.mpo_transfer(site) == [[I]]
    assert state.periodic_expectation(3, [site]) == I / 2
    infinite = state.thermodynamic("lambda")
    assert infinite.expectation([site]) == I / 2
    assert infinite.correlation_length().is_zero()
    with pytest.raises(ValueError):
        state.periodic_expectation(0, [site])


def test_mps_periodic_normalization_preserves_guards() -> None:
    z = Symbol("z")
    expectation = lattice.UniformMps([[[z]]]).periodic_expectation(1, [])
    assert expectation.without_conditions() == 1
    assert expectation.conditions


def test_aklt_bond_energy_spin_correlations_and_schmidt_weights() -> None:
    state = lattice.aklt_mps()
    infinite = state.thermodynamic("lambda")
    bond = lattice.aklt_bond_hamiltonian()
    spin_z = lattice.aklt_spin_z()
    assert state.periodic_expectation(5, bond) == Fraction(-2, 3)
    assert infinite.expectation(bond) == Fraction(-2, 3)
    assert infinite.expectation([lattice.MpoSite([[spin_z]])]).is_zero()
    for r in range(1, 4):
        assert infinite.two_point(spin_z, spin_z, r) == Fraction(4, 3) * Fraction(-1, 3) ** r
    assert infinite.entanglement_spectrum("eta") == [(Fraction(1, 2), 2)]
    with pytest.raises(ValueError):
        infinite.two_point(spin_z, spin_z, 0)


def _pauli(x: float, y: float, z: float) -> list[list[complex]]:
    return [[z, complex(x, -y)], [complex(x, y), -z]]
