"""Exercise the exact mathematics bindings and notebook representations."""

from __future__ import annotations

from fractions import Fraction

import pytest
from symrs import E, pde
from symrs import algebra as alg
from symrs import calculus as calc
from symrs import solvers as sol


def test_permutations_and_group_certificates() -> None:
    p = alg.Permutation([1, 2, 0])
    assert p.compose(p.inverse()).images == [0, 1, 2]
    assert p.is_even()
    assert p._repr_latex_().startswith("$")
    with pytest.raises(ValueError):
        alg.Permutation([1, 1])

    group = alg.FiniteGroup.symmetric(3)
    assert group.order == 6
    assert sorted(size for _, size in group.conjugacy_classes()) == [1, 2, 3]
    assert group.sylow_subgroup(3).order == 3
    assert group.burnside_orbit_count(3) == 10
    assert alg.FiniteGroup.alternating(4).order == 12
    assert alg.FiniteGroup.dihedral(5).order == 10
    assert alg.FiniteGroup.from_generators(3, [p]).order == 3
    table = group.character_table()
    assert table.verify_row_orthogonality() and table.verify_column_orthogonality()
    assert "<table>" in table._repr_html_()


def test_generating_functions_polya_and_species() -> None:
    egf = alg.Egf([0, 1, 0, 0])
    assert egf.exp().coefficients == [1, 1, 1, 1]
    assert egf.exp().log().coefficients == egf.coefficients
    assert alg.Ogf([1, -1, 0, 0]).inverse().coefficients == [1, 1, 1, 1]
    index = alg.CycleIndex.from_group(alg.FiniteGroup.cyclic(3))
    assert index.count_colorings(2) == 4
    assert sorted(index.terms()) == [([1, 1, 1], Fraction(1, 3)), ([3], Fraction(2, 3))]
    assert index.inventory(["r", "b"]) == E("r^3 + r^2*b + r*b^2 + b^3")
    orders = alg.SpeciesCycleIndex.primitive("list", 4)
    assert orders.egf().coefficients == [1, 1, 2, 6, 24]
    assert orders.ogf().coefficients == [1, 1, 1, 1, 1]
    assert alg.singularity_transfer(0, 0).coefficient_weights(0, 0, 2, 0) == [1]


def test_diamond_order_and_formal_concept_lattice() -> None:
    poset = alg.Poset.from_edges(4, [(0, 1), (0, 2), (1, 3), (2, 3)])
    assert poset.linear_extensions() == [[0, 1, 2, 3], [0, 2, 1, 3]]
    assert poset.mobius(0, 3) == 1
    chains, antichain = poset.dilworth_decomposition()
    assert len(chains) == len(antichain) == 2
    assert "<svg" in poset._repr_svg_()
    lattice = alg.Lattice(poset)
    assert lattice.is_boolean()
    assert lattice.meet(1, 2) == 0 and lattice.join(1, 2) == 3
    assert lattice.lfp([1, 3, 3, 3]) == (3, [0, 1, 3])
    assert lattice.gfp([0, 0, 0, 2]) == (0, [3, 2, 0])
    assert alg.HeytingAlgebra(lattice).pseudocomplement(1) == 2
    adjunction = alg.GaloisConnection(poset, poset, [0, 1, 2, 3], [0, 1, 2, 3])
    assert adjunction.closure(2) == 2
    _, concepts = alg.FormalContext(2, 2, [(0, 0), (1, 1)]).concept_lattice()
    assert sorted(concepts) == [([], [0, 1]), ([0], [0]), ([0, 1], []), ([1], [1])]
    with pytest.raises(ValueError):
        alg.Poset.from_edges(2, [(0, 1), (1, 0)])


def test_curves_and_exact_canonical_forms() -> None:
    cusp = alg.PlaneCurve("y^2 - x^3", "x", "y")
    (singularity,) = cusp.singularities()
    assert (singularity.multiplicity, singularity.delta, singularity.geometric_branches) == (
        2,
        1,
        1,
    )
    (branch,) = cusp.puiseux_branches((0, 0), 5)
    assert branch.ramification_index == 2
    assert alg.projective_plane_genus("y^2*z - x^3", ["x", "y", "z"]) == 0
    cycle = alg.projective_curve_intersection("x", "x*z - y^2", ["x", "y", "z"])
    assert cycle.bezout_number == 2
    assert cycle.point_lengths[0][1:] == (1, 2)

    smith, _, _ = alg.smith_normal_form([[2, 4], [6, 16]])
    assert smith == [[2, 0], [0, 4]]
    hermite, _ = alg.hermite_normal_form([[2, 4], [6, 16]])
    assert hermite == [[2, 0], [0, 4]]
    jordan, _ = alg.jordan_normal_form([[2, 1], [0, 2]])
    assert jordan == [[E(2), E(1)], [E(0), E(2)]]
    form, _, _ = alg.rational_canonical_form([[1, 0], [0, 2]])
    assert form == [[E(0), E(-2)], [E(1), E(3)]]


def test_fusion_hopf_and_superalgebra() -> None:
    ring = alg.FusionRing.fibonacci()
    assert ring.fusion_matrix(1) == [[0, 1], [1, 1]]
    modular = alg.ModularData.fibonacci()
    assert modular.verify_verlinde()
    assert modular.partition_function(1) == E(2)
    braided = alg.BraidedFusionCategory.semion()
    assert braided.verify_pentagon() and braided.verify_hexagon()
    assert alg.HopfAlgebra.sweedler().verify_axioms()
    assert alg.q_number(2, 2) == E(Fraction(5, 2))
    assert alg.verify_quantum_yang_baxter(2, 1, 1, 1)
    odd = alg.Grassmann.generator(0)
    assert (odd * odd).terms() == {}
    supermatrix = alg.SuperMatrix(1, [[4, 0], [0, 2]])
    assert supermatrix.supertrace().body == E(2)
    assert supermatrix.berezinian().body == E(2)
    assert alg.LieSuperalgebra.gl(1, 1).dimension == 4
    assert alg.EnvelopingAlgebra.sl2().canonical_quadratic_casimir()


def test_asymptotic_and_approximation_coefficients() -> None:
    wkb = calc.wkb_expansion(4, "x", 2)
    assert [c.without_conditions() for c in wkb.logarithmic_derivative_coefficients] == [
        E(2),
        E(0),
        E(0),
    ]
    assert [c.without_conditions() for c in calc.stirling_coefficients(2)] == [
        E(1),
        E(Fraction(1, 12)),
        E(Fraction(1, 288)),
    ]
    assert calc.borel_transform([1, 1, 2, 6]) == [1, 1, 1, 1]
    assert [order for _, _, order in calc.borel_ray_poles("1/(1-t)", "t", (1, 0))] == [1]
    assert calc.borel_ray_poles("1/(1-t)", "t", (-1, 0)) == []
    assert calc.ChebyshevSeries([0, 0, 1]).coefficients == [Fraction(1, 2), 0, Fraction(1, 2)]
    assert calc.BarycentricInterpolator([(0, 0), (1, 1), (2, 4)]).evaluate(
        Fraction(1, 2)
    ) == Fraction(1, 4)
    pade = calc.pade_approximant([1, 1, Fraction(1, 2)], 1, 1)
    assert pade.numerator == [E(1), E(Fraction(1, 2))]
    assert pade.denominator == [E(1), E(Fraction(-1, 2))]
    approximation = calc.remez_minimax(lambda x: x * x, (-1, 1), 0)
    assert approximation.evaluate(0) == pytest.approx(0.5)
    assert approximation.max_abs_error == pytest.approx(0.5)


def test_fourier_projection_and_complex_zero_count() -> None:
    series = calc.FourierSeries(3, "x", -1, 1)
    assert series.real_coefficients(3) == (E(0), E(0))
    assert series.partial_sum(2) == E(3)
    mean_square, constant_energy, _ = series.parseval()
    assert mean_square == constant_energy == E(9)
    assert calc.FourierSeries.half_range("x", "x", 1, odd=True).real_coefficients(1)[0] == E(0)
    conjugation = calc.Mobius((0, 0), (1, 0), (1, 0), (0, 0))
    assert conjugation.apply((0, 0)) is None
    assert conjugation.apply(None) == E(0)
    assert conjugation.compose(conjugation).kind == "identity"
    contour = calc.Contour.rectangle((-2, -2), (2, 2))
    assert contour.zero_count([(-1, 0), (0, 0), (1, 0)]) == 2
    assert contour.argument_principle([(-1, 0), (0, 0), (1, 0)], [(0, 0), (1, 0)]) == 1


def test_convex_analysis_and_distributional_jumps() -> None:
    assert sol.is_convex_polynomial("x^2 + y^2", ["x", "y"])
    assert not sol.is_convex_polynomial("x*y", ["x", "y"])
    derivative = sol.subdifferential("x^2", ["x"], [3], ["u"])
    assert derivative.kind == "singleton" and derivative.point == [E(6)]
    conjugate = sol.fenchel_conjugate("x^2", ["x"], ["u"])
    assert conjugate.branches is not None
    assert len(conjugate.branches) == 1
    assert conjugate.branches[0][1].subs({"u": 6}) == E(9)
    assert calc.distributional_derivative("Heaviside(x)", "x", 1) == E("DiracDelta(x)")
    assert calc.piecewise_jump_derivative(0, 3, "x", 0, 1) == E("3*DiracDelta(x)")


def test_exact_polyhedra_and_transport() -> None:
    triangle = sol.Polyhedron.from_halfspaces(2, [([-1, 0], 0), ([0, -1], 0), ([1, 1], 1)])
    assert triangle.volume() == Fraction(1, 2)
    assert triangle.ehrhart().evaluate(3) == 10
    assert triangle.lattice_point_count(2) == 6
    assert len(triangle.face_lattice().faces) == 8
    assert "<svg" in triangle.face_lattice()._repr_svg_()
    plan, cost = sol.kantorovich_transport([1, 1], [1, 1], [[0, 1], [1, 0]])
    assert plan == [[1, 0], [0, 1]]
    assert cost == 0
    with pytest.raises(ValueError, match="balanced"):
        sol.kantorovich_transport([1], [2], [[0]])


def test_discrete_optimization_and_tropical_paths() -> None:
    result = sol.solve_milp([[2, 1]], [3], [1, 0], [True, False])
    assert result.status == "optimal" and result.primal == [1, 1]
    assert result.objective_value == result.dual_upper_bound == 1
    assert sol.is_totally_unimodular([[1, -1, 0], [0, 1, -1]])
    assert not sol.is_totally_unimodular([[1, 1], [1, -1]])
    flow = sol.min_cost_flow(3, 0, 2, [(0, 1, 2, 1), (1, 2, 2, 3), (0, 2, 1, 1)])
    assert (flow.value, flow.cost) == (3, 9)
    matrix = sol.TropicalMatrix([[None, 2, None], [None, None, 3], [None, None, None]])
    assert matrix.kleene_star().entries[0] == [0, 2, 5]
    scalar_matrix = sol.TropicalMatrix([[2]])
    assert scalar_matrix.cycle_mean() == 2
    assert scalar_matrix.eigenspaces() == [(2, [[0]])]
    with pytest.raises(ValueError, match="improving cycle"):
        sol.TropicalMatrix([[-1]]).kleene_star()
    polynomial = sol.TropicalPolynomial(1, [([0], 0), ([1], 0)])
    assert polynomial.evaluate([0]) == (0, [0, 1])


def test_dynamics_variations_and_integral_equations() -> None:
    linearization = sol.linearize_equilibrium(["-x", "y"], ["x", "y"], [0, 0])
    assert sol.classify_linearization(linearization) == "Saddle"
    with pytest.raises(ValueError):
        sol.linearize_equilibrium(["x"], ["x"], [1])
    assert sol.floquet_piecewise_constant([([[0]], 2)]).monodromy == [[E(1)]]
    green = sol.sturm_liouville_green("x", "s", (0, 1), 1, 0, [1, "x"])
    assert green._repr_latex_().startswith("$")
    jets = sol.VariationalJet(["t"], ["q"])
    velocity = jets.coordinate("q", [1])
    problem = sol.VariationalProblem(jets, 1, velocity**2 / 2)
    assert problem.euler_lagrange() == [-jets.coordinate("q", [2])]
    phase = sol.PhaseSpace([("x", "xi")])
    assert phase.compose("x", "xi", 0) == E("x*xi")
    kernel = sol.FredholmKernel("x", "t", (0, 1), [(1, 1)])
    assert kernel.solve(1, Fraction(1, 2)).particular == E(2)


def test_whitney_forms_and_discrete_exterior_calculus() -> None:
    edge = pde.whitney_form(2, [0, 1])
    assert edge.trace([0, 1]).integrate() == 1
    assert edge.exterior_derivative().integrate() == 1
    potential = pde.ReferenceForm(2, 0, [(0, "x1*x2")])
    assert potential.exterior_derivative().exterior_derivative() == pde.ReferenceForm(2, 2, [])
    element = pde.FeecElement.nedelec(2, 1)
    assert len(element.shape_functions) == 3
    basis = element.shape_functions[0]
    assert element.interpolate(basis) == basis
    assert "<section" in element._repr_html_()
    mesh = pde.CircumcentricMesh([(0, 0), (2, 0), (1, 2)], [(0, 1, 2)])
    assert mesh.laplacian(0, [1, 1, 1]) == [0, 0, 0]
    assert "<svg" in mesh._repr_svg_()


def test_runge_kutta_and_von_neumann_stability() -> None:
    rk = pde.ButcherTableau.rk4()
    assert rk.verifies_order(4) and not rk.verifies_order(5)
    assert [tree.order for tree in pde.RootedTree.through_order(3)] == [1, 2, 3, 3]
    assert not rk.stability_function().is_a_stable()
    radau = pde.ButcherTableau.radau_iia()
    assert radau.stability_function().is_l_stable() and radau.is_algebraically_stable()
    bound = pde.cfl_interval("ftcs_heat")
    assert bound == (0, Fraction(1, 2))
    stable = pde.LinearUpdate.standard("ftcs_heat", Fraction(1, 2))
    assert stable.amplification().is_stable()
    assert stable.modified_equation(2) == [0, 0, Fraction(1, 2)]
    assert not pde.LinearUpdate.standard("ftcs_heat", 1).amplification().is_stable()
