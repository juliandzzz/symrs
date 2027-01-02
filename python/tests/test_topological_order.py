"""Public workflows for exact intrinsic topological orders."""

from fractions import Fraction
from importlib import import_module

import pytest
from symrs import E, I, log
from symrs.condmat import topological_order as top


def test_submodule_and_resource_limits():
    assert import_module("symrs.condmat.topological_order") is top
    assert top.FusionRing.__module__ == "symrs.condmat.topological_order"
    limits = top.TopologicalOrderLimits(
        max_rank=2,
        max_k_matrix_dim=1,
        max_group_order=3,
        max_lagrangian_search_order=3,
        max_groebner_degree=4,
        max_groebner_basis=5,
        max_hilbert_dim=3,
        max_tube_dim=3,
    )
    assert top.TopologicalOrderLimits().max_rank > limits.max_rank
    assert (
        limits.max_k_matrix_dim,
        limits.max_group_order,
        limits.max_lagrangian_search_order,
    ) == (1, 3, 3)
    assert (limits.max_groebner_degree, limits.max_groebner_basis) == (4, 5)
    assert (limits.max_hilbert_dim, limits.max_tube_dim) == (3, 3)
    with pytest.raises(ValueError, match="resource limit `rank` exceeded"):
        top.solve_pentagon(top.zn_fusion_ring(3), limits=limits)
    with pytest.raises(ValueError, match="resource limit `rank` exceeded"):
        top.solve_hexagon(top.ising_category(), limits=limits)
    with pytest.raises(ValueError, match="max_k_matrix_dim"):
        top.KMatrix([[0, 2], [2, 0]], limits=limits)
    k = top.toric_code_k_matrix()
    with pytest.raises(ValueError, match="max_group_order"):
        k.discriminant_group().elements(limits)
    with pytest.raises(ValueError, match="max_group_order"):
        k.modular_data(limits)
    with pytest.raises(ValueError, match="max_lagrangian_search_order"):
        k.lagrangian_subgroups(top.TopologicalOrderLimits(max_lagrangian_search_order=3))
    with pytest.raises(ValueError, match="max_hilbert_dim"):
        top.StringNetModel(
            top.toric_code_category(), top.TrivalentGraph.theta_graph(), limits=limits
        )
    with pytest.raises(ValueError, match="max_tube_dim"):
        top.TubeAlgebra(top.toric_code_category(), limits=limits)


def test_fusion_ring_queries_and_invalid_indices():
    ring = top.FusionRing(["1", "<anyon>"], [0, 1], [[[1, 0], [0, 1]], [[0, 1], [1, 1]]])
    assert (ring.rank, ring.vacuum, ring.labels, ring.duals) == (2, 0, ["1", "<anyon>"], [0, 1])
    assert ring.label(1) == "<anyon>" and ring.index_of("<anyon>") == 1
    assert ring.index_of("absent") is None
    assert ring.dual(1) == 1 and ring.is_self_dual(1)
    assert ring.is_commutative() and ring.is_multiplicity_free()
    assert not ring.is_pointed() and not ring.is_abelian()
    assert ring.n(1, 1, 0) == 1 and ring.fuse(1, 1) == [(0, 1), (1, 1)]
    assert ring.fusion_matrix(1) == [[0, 1], [1, 1]]
    assert ring.admissible_triples() == [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0), (1, 1, 1)]
    phi = (1 + E("sqrt(5)")) / 2
    assert ring.quantum_dimensions()[1].equals(phi)
    assert ring.total_quantum_dimension_squared().equals(2 + phi)
    assert (ring.total_quantum_dimension() ** 2).equals(2 + phi)
    assert ring.topological_entanglement_entropy().equals(log(ring.total_quantum_dimension()))
    html = ring._repr_html_()
    assert "&lt;anyon&gt;" in html and "<anyon>" not in html
    assert "Quantum dimension" in html and "⊗" in html
    assert ring._repr_latex_().startswith("$d_")
    for query in (ring.label, ring.dual, ring.is_self_dual, ring.fusion_matrix):
        with pytest.raises(ValueError, match="object index 2 out of range"):
            query(2)
    with pytest.raises(ValueError, match="fusion tensor"):
        top.FusionRing(["1", "x"], [0, 1], [[[1]]])


@pytest.mark.parametrize(
    ("factory", "args", "rank", "pointed", "abelian"),
    [
        (top.zn_fusion_ring, (3,), 3, True, True),
        (top.fibonacci_ring, (), 2, False, False),
        (top.ising_ring, (), 3, False, False),
        (top.su2_k_ring, (3,), 4, False, False),
        (top.rep_s3_ring, (), 3, False, False),
    ],
)
def test_fusion_ring_catalog(factory, args, rank, pointed, abelian):
    ring = factory(*args)
    assert (ring.rank, ring.is_pointed(), ring.is_abelian()) == (rank, pointed, abelian)
    assert ring.fusion_matrix(ring.vacuum) == [
        [int(a == b) for b in range(rank)] for a in range(rank)
    ]


@pytest.mark.parametrize(
    ("factory", "args", "rank"),
    [
        (top.zn_category, (3,), 3),
        (top.zn_twisted_category, (3, 1), 3),
        (top.toric_code_category, (), 2),
        (top.double_semion_category, (), 2),
        (top.fibonacci_category, (), 2),
        (top.ising_category, (), 3),
        (top.su2_k_category, (4,), 5),
        (top.vec_s3_category, (), 6),
        (top.rep_s3_category, (), 3),
    ],
)
def test_associator_catalog(factory, args, rank):
    category = factory(*args)
    assert category.ring.rank == rank and category.verify_triangle()
    pentagon = category.verify_pentagon()
    assert pentagon.is_valid() and pentagon.checked_count > 0 and not pentagon.residuals
    unitary = category.verify_unitarity()
    assert unitary.is_valid() and unitary.blocks_checked > 0 and not unitary.residuals


def test_associator_constructor_and_failed_certificates():
    ring = top.zn_fusion_ring(2)
    key = (1, 1, 1, 1, 0, 0)
    category = top.FusionCategory(ring, {key: Fraction(-1)}, verify=True)
    assert category.f_symbol(*key) == -1
    assert category.f_symbol(1, 1, 1, 0, 0, 0) == 0
    assert category.f_matrix(1, 1, 1, 1) == ([0], [0], [[-1]])
    assert category.f_matrix(1, 1, 1, 0) == ([], [], [])
    assert category.frobenius_schur_indicator(1) == -1
    assert "Schur indicator" in category._repr_html_()
    assert "Pentagon: pass" in category.verify_pentagon()._repr_html_()
    bad = top.FusionCategory(ring, {key: "2"})
    pentagon = bad.verify_pentagon()
    assert not pentagon.is_valid() and pentagon.checked_count == 16
    indices, value = pentagon.residuals[0]
    assert indices == (1, 1, 1, 1, 0, 0, 1, 0, 1) and value != 0
    assert "Pentagon: fail" in pentagon._repr_html_()
    unitary = bad.verify_unitarity()
    assert not unitary.is_valid() and unitary.residuals == [((1, 1, 1, 1), (0, 0), E(3))]
    assert "Unitarity: fail" in unitary._repr_html_()
    with pytest.raises(ValueError, match="pentagon"):
        top.FusionCategory(ring, {key: 2}, verify=True)


def test_exact_gauge_witness_and_obstruction():
    fib = top.fibonacci_category()
    gauged = fib.apply_gauge({(1, 1, 0): 3, (1, 1, 1): 2})
    assert gauged.verify_pentagon().is_valid() and not gauged.verify_unitarity().is_valid()
    result = fib.check_gauge_equivalence(gauged)
    assert result.is_equivalent() and result.status == "equivalent" and result.reason is None
    assert result.gauge_factors is not None
    reconstructed = fib.apply_gauge(result.gauge_factors)
    for a in range(2):
        for b in range(2):
            assert reconstructed.f_symbol(1, 1, 1, 1, a, b).equals(
                gauged.f_symbol(1, 1, 1, 1, a, b)
            )
    assert "Gauge factor" in result._repr_html_()
    obstruction = top.zn_category(3).check_gauge_equivalence(top.zn_twisted_category(3, 1))
    assert not obstruction.is_equivalent() and obstruction.status == "inequivalent"
    assert obstruction.gauge_factors is None and obstruction.reason
    assert "inequivalent" in obstruction._repr_html_()


def test_pentagon_solver_includes_nonunitary_solution_only_on_request():
    ring = top.fibonacci_ring()
    unitary = top.solve_pentagon(ring)
    solutions = top.solve_pentagon(ring, include_nonunitary=True)
    assert len(unitary) == 1 and len(solutions) == 2
    assert all(solution.verify_pentagon().is_valid() for solution in solutions)
    assert sum(solution.verify_unitarity().is_valid() for solution in solutions) == 1
    assert unitary[0].f_symbol(1, 1, 1, 1, 0, 0).equals((E("sqrt(5)") - 1) / 2)
    cyclic = top.solve_pentagon(top.zn_fusion_ring(2))
    assert len(cyclic) == 2
    assert all(any(c.f_symbol(1, 1, 1, 1, 0, 0) == sign for c in cyclic) for sign in (-1, 1))


def test_k_matrix_exact_statistics_and_unbounded_integers():
    k = top.KMatrix([[3]], charge_vector=[1], spin_vector=[1])
    assert (k.dim, k.entries, k.charge_vector, k.spin_vector, k.determinant) == (
        1,
        [[3]],
        [1],
        [1],
        3,
    )
    assert k.is_fermionic() and not k.is_bosonic() and not k.is_unimodular()
    assert k.signature() == (1, 0, 1) and k.chiral_central_charge == 1
    assert k.ground_state_degeneracy_torus() == 3 and k.ground_state_degeneracy(3) == 27
    assert k.inverse() == [[Fraction(1, 3)]]
    assert isinstance(k.hall_conductance(), Fraction) and k.hall_conductance() == Fraction(1, 3)
    assert k.anyon_charge([1]) == Fraction(1, 3)
    assert k.topological_spin([1]) == Fraction(1, 6)
    assert k.raw_self_statistics([4]) == Fraction(8, 3)
    assert k.mutual_statistics([-1], [1]) == Fraction(2, 3)
    boson = top.laughlin_k_matrix(2)
    assert boson.exchange_phase([1]) == I and boson.braiding_phase([1], [1]) == -1
    assert boson.topological_entanglement_entropy().equals(log(E("sqrt(2)")))
    huge = 2**80 + 1
    assert top.KMatrix([[huge]]).determinant == huge
    with pytest.raises(ValueError, match="K-matrix"):
        k.modular_data()
    with pytest.raises(ValueError, match="K-matrix"):
        top.KMatrix([[0]])
    assert "bmatrix" in k._repr_latex_() and "K" in k._repr_html_()


def test_lattice_congruence_and_discriminant_cosets():
    k = top.KMatrix([[2, 2], [2, 8]])
    basis = [[1, 1], [0, 1]]
    transformed = k.apply_gl_z_transform(basis)
    assert transformed.entries == [[2, 4], [4, 14]]
    assert k.verify_congruence(transformed, basis)
    assert k.is_stably_equivalent_invariants(transformed)
    group = k.discriminant_group()
    assert (group.invariant_factors, group.smith_diagonal, group.order) == ([2, 6], [2, 6], 12)
    assert not group.is_trivial() and len(group.elements()) == 12
    u, v = group.u_matrix(), group.v_matrix()
    diagonal = [
        [
            sum(u[a][i] * k.entries[i][j] * v[j][b] for i in range(2) for j in range(2))
            for b in range(2)
        ]
        for a in range(2)
    ]
    assert diagonal == [[2, 0], [0, 6]]
    for a in group.elements():
        b = [a[0] + 4, a[1] + 16]
        assert group.canonicalize(b) == a and group.are_equivalent(a, b)
        assert group.add_cosets(a, group.negate_coset(a)) == [0, 0]
    assert not group.are_equivalent([0, 0], [0, 1])
    assert "Smith" in group._repr_html_()
    stacked = top.laughlin_k_matrix(3).stack(top.laughlin_k_matrix(-2))
    assert stacked.entries == [[3, 0], [0, -2]]
    assert stacked.hall_conductance() == Fraction(-1, 6)
    assert (
        k.charge_vector is None and k.hall_conductance() is None and k.anyon_charge([0, 0]) is None
    )


def test_abelian_modular_data_and_lagrangian_boundaries():
    k = top.toric_code_k_matrix()
    data = k.modular_data()
    assert data.anyons == k.discriminant_group().elements()
    assert data.s_matrix[0] == [Fraction(1, 2)] * 4
    assert data.t0_diagonal == data.t_diagonal == [1, 1, 1, -1]
    assert data.t0_matrix() == data.t_matrix()
    assert data.t_matrix()[0] == [1, 0, 0, 0]
    assert data.gauss_sum == 1 and data.verify_unitarity() and data.verify_modular_relations()
    assert "S =" in data._repr_latex_() and "T =" in data._repr_latex_()
    assert "symrs-badge" in data._repr_html_()
    subgroups = k.lagrangian_subgroups()
    assert sorted(subgroup.generators for subgroup in subgroups) == [[[0, 1]], [[1, 0]]]
    assert all(
        subgroup.elements[0] == [0, 0] and len(subgroup.elements) == 2 for subgroup in subgroups
    )
    assert "generat" in subgroups[0]._repr_html_().lower()
    semion = top.double_semion_k_matrix()
    assert k.is_gappable_boundary() and semion.is_gappable_boundary()
    assert not k.is_stably_equivalent_invariants(semion)
    assert len(semion.lagrangian_subgroups()) == 1


def test_abelian_catalog_gauge_hierarchy_bilayer_and_invertible_orders():
    assert top.zn_gauge_k_matrix(3).entries == [[0, 3], [3, 0]]
    assert top.twisted_zn_gauge_k_matrix(3, 1).entries == [[2, 3], [3, 0]]
    assert top.jain_k_matrix(3).hall_conductance() == Fraction(3, 7)
    assert top.halperin_k_matrix(3, 3, 1).hall_conductance() == Fraction(1, 2)
    e8 = top.e8_k_matrix()
    assert e8.signature() == (8, 0, 8) and e8.is_unimodular()
    assert e8.discriminant_group().is_trivial() and e8.modular_data().verify_modular_relations()
    assert not e8.is_gappable_boundary()


@pytest.mark.parametrize(
    ("factory", "args", "rank", "charge"),
    [
        (top.semion_category, (), 2, Fraction(1)),
        (top.antisemion_category, (), 2, Fraction(7)),
        (top.toric_code_mtc, (), 4, Fraction(0)),
        (top.double_semion_mtc, (), 4, Fraction(0)),
        (top.fibonacci_mtc, (), 2, Fraction(14, 5)),
        (top.ising_mtc, (), 3, Fraction(1, 2)),
        (top.su2_k_mtc, (2,), 3, Fraction(3, 2)),
        (top.zn_modular_category, (3, 1), 3, Fraction(2)),
    ],
)
def test_modular_catalog(factory, args, rank, charge):
    braided = factory(*args)
    assert braided.ring.rank == braided.fusion_category.ring.rank == rank
    assert (
        braided.verify_hexagon().is_valid()
        and braided.verify_balancing()
        and braided.verify_unitarity()
    )
    assert braided.mueger_center() == [0] and braided.is_modular() and not braided.is_symmetric()
    data = braided.modular_data()
    assert data.is_modular() and data.chiral_central_charge_mod_8 == charge
    assert data.verify_s_unitarity() and data.verify_s_symmetry()
    assert (
        data.verify_s_squared_is_charge_conjugation()
        and data.verify_verlinde()
        and data.verify_modular_st_relation()
    )
    assert len(data.s_matrix) == rank and data.t_diagonal == braided.topological_twists()
    assert data.ground_state_degeneracy_torus() == rank and data.ground_state_degeneracy(0) == 1
    assert data.topological_entanglement_entropy.equals(log(data.total_quantum_dimension))


def test_braiding_constructor_hexagon_failure_and_symmetric_category():
    braided = top.BraidedCategory(top.zn_twisted_category(2, 1), {(1, 1, 0): I}, verify=True)
    assert braided.r_symbol(1, 1, 0) == I
    assert braided.double_braid(1, 1, 0) == -1
    assert braided.topological_twist(1) == I
    assert "symrs-badge" in braided._repr_html_()
    data = braided.modular_data()
    assert "S =" in data._repr_latex_() and "T =" in data._repr_latex_()
    assert "symrs-badge" in data._repr_html_()
    wrong = top.BraidedCategory(top.zn_category(2), {(1, 1, 0): I})
    report = wrong.verify_hexagon()
    assert not report.is_valid() and report.checked_count == 16
    first, second = report.residuals
    assert {first[0], second[0]} == {"first", "second"}
    assert first[1] == (1, 1, 1, 1, 0, 0) and first[2] != 0
    assert ": fail" in report._repr_html_().lower()
    with pytest.raises(ValueError, match="hexagon"):
        top.BraidedCategory(top.zn_category(2), {(1, 1, 0): I}, verify=True)
    symmetric = top.svec_category()
    assert symmetric.is_symmetric() and symmetric.mueger_center() == [0, 1]
    singular = symmetric.modular_data()
    assert not singular.is_modular() and not singular.verify_verlinde()
    assert singular.chiral_central_charge_mod_8 is None and singular.gauss_sum_plus == 0


def test_hexagon_solve_and_deligne_product():
    chiralities = top.solve_hexagon(top.fibonacci_category())
    assert len(chiralities) == 2
    assert all(solution.verify_hexagon().is_valid() for solution in chiralities)
    assert {c.modular_data().chiral_central_charge_mod_8 for c in chiralities} == {
        Fraction(14, 5),
        Fraction(26, 5),
    }
    product = top.deligne_product(top.fibonacci_mtc(), top.semion_category()).modular_data()
    assert product.chiral_central_charge_mod_8 == Fraction(19, 5)
    assert [product.ground_state_degeneracy(g) for g in range(4)] == [1, 4, 20, 120]


def test_graph_constructors_and_boundary_constraints():
    polygon = top.TrivalentGraph.n_gon_plaquette(2)
    assert (polygon.vertex_count, polygon.edge_count, polygon.plaquette_count) == (2, 4, 1)
    assert polygon.boundary_edges == [2, 3] and polygon.genus is None
    assert top.TrivalentGraph.theta_graph().genus == top.TrivalentGraph.tetrahedron().genus == 0
    assert (
        top.TrivalentGraph.torus_minimal().genus
        == top.TrivalentGraph.torus_honeycomb(1, 2).genus
        == 1
    )
    assert "<svg" in polygon._repr_svg_()
    with pytest.raises(ValueError, match="graph"):
        top.TrivalentGraph.n_gon_plaquette(0)
    model = top.StringNetModel(top.zn_category(3), polygon, boundary=[(2, 1), (3, 2)])
    assert model.graph.edge_count == 4 and model.category.ring.rank == 3 and model.hilbert_dim == 3
    assert model.admissible_states() == [[0, 1, 1, 2], [1, 2, 1, 2], [2, 0, 1, 2]]
    assert model.verify_vertex_plaquette_commutation(0, 0)
    assert "Hilbert" in model._repr_html_()


def test_string_net_sparse_operators_and_closed_surface_ground_space():
    category = top.toric_code_category()
    model = top.StringNetModel(category, top.TrivalentGraph.torus_minimal())
    assert model.verify_plaquette_fusion_algebra(0) and model.verify_projector(0)
    assert model.ground_state_degeneracy() == 4
    loop = model.plaquette_operator_s(0, 0)
    assert loop.equals(model.vertex_projector(0))
    projector = model.plaquette_projector(0)
    assert projector.equals(model.ground_state_projector())
    assert projector.trace() == 4 and projector.dimension == model.hilbert_dim
    assert projector.equals(projector.adjoint()) and projector.equals(projector.multiply(projector))
    dense = projector.to_dense()
    assert len(dense) == projector.dimension and projector.entry(projector.dimension, 0) is None
    assert all(
        dense[row][col] == value == projector.entry(row, col)
        for row, col, value in projector.entries()
    )
    assert "<svg" in projector._repr_svg_() and "bmatrix" in (projector._repr_latex_() or "")
    sphere = top.StringNetModel(category, top.TrivalentGraph.tetrahedron())
    ground = sphere.ground_state_projector()
    assert sphere.ground_state_degeneracy() == 1 and sphere.verify_commutation(0, 1)
    assert sphere.hamiltonian().multiply(ground).trace() == -(
        sphere.graph.vertex_count + sphere.graph.plaquette_count
    )


@pytest.mark.parametrize(
    ("factory", "dim", "rank", "total"),
    [
        (top.toric_code_category, 4, 4, E(2)),
        (top.double_semion_category, 4, 4, E(2)),
        (top.fibonacci_category, 7, 4, (5 + E("sqrt(5)")) / 2),
        (top.ising_category, 12, 9, E(4)),
        (top.rep_s3_category, 17, 8, E(6)),
        (top.vec_s3_category, 36, 8, E(6)),
    ],
)
def test_tube_and_drinfeld_center_spectra(factory, dim, rank, total):
    category = factory()
    tube = top.TubeAlgebra(category)
    assert tube.dim == len(tube.basis()) == len(tube.identity()) == dim
    assert all(len(indices) == 4 for indices in tube.basis())
    assert tube.verify_associativity()
    basis = tube.center_basis()
    assert len(basis) == rank and all(len(vector) == dim for vector in basis)
    assert len(tube.dehn_twist_on_center()) == rank
    assert "tube algebra" in tube._repr_html_().lower()
    center = tube.drinfeld_center()
    assert center.rank == len(center.anyons) == len(center.s_matrix) == rank
    assert center.total_quantum_dimension.equals(total)
    assert center.topological_entanglement_entropy.equals(log(center.total_quantum_dimension))
    assert center.verify_idempotents() and center.verify_modular_relations()
    assert len(center.fusion_rules) == rank and len(center.t_diagonal) == rank
    dimensions = category.ring.quantum_dimensions()
    for anyon in center.anyons:
        assert anyon.label and len(anyon.central_idempotent) == dim
        assert anyon.topological_spin == center.t_diagonal[anyon.index]
        assert anyon.quantum_dimension.equals(sum(m * dimensions[a] for a, m in anyon.flux_support))
    assert "symrs-badge" in center._repr_html_()
    assert "flux support" in center.anyons[0]._repr_html_().lower()
    for i, coefficient in enumerate(tube.identity()):
        if coefficient == 1:
            assert tube.multiply(i, i) == [(i, 1)]
