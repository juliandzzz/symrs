"""Static and runtime typing contract regressions for public `symrs` APIs.

Checked by both `ty check` (including `--python-version 3.9`) and `pytest`.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import symrs as sr
from numpy.typing import NDArray
from symrs import (
    Expr,
    Float,
    NativeEvaluator,
    Symbol,
    Transformer,
    circuits,
    distributed,
    hep,
    interop,
    mechanics,
    numerics,
    quantum,
    sparse_ad,
    verify,
)

_PACKAGE_DIR = Path(sr.__file__).resolve().parent


class _SingleRankComm:
    """Minimal rank-1 communicator matching `symrs.distributed` protocols."""

    def Get_rank(self) -> int:
        return 0

    def Get_size(self) -> int:
        return 1

    def send(self, obj: Any, dest: int, tag: int = 0) -> None:
        _ = (obj, dest, tag)

    def recv(self, source: int, tag: int = 0) -> Any:
        raise AssertionError(f"unexpected recv from {source} (tag={tag})")

    def bcast(self, obj: Any, root: int = 0) -> Any:
        assert root == 0
        return obj

    def gather(self, sendobj: Any, root: int = 0) -> list[Any]:
        assert root == 0
        return [sendobj]


def _expect_expr(value: Expr) -> Expr:
    return value


def _expect_bytes(value: bytes) -> bytes:
    return value


def _hep_type_annotations(
    family: hep.IntegralFamily,
    seed: hep.BoundarySeed,
    series: hep.LaurentSeries,
    graph: hep.FeynmanGraph,
    word: hep.HyperlogWord,
) -> tuple[hep.IntegralFamily, hep.BoundarySeed, hep.LaurentSeries, hep.FeynmanGraph, hep.HyperlogWord]:
    return (family, seed, series, graph, word)


def _hep_optional_model_types(
    model: hep.UfoModel | None,
    point: hep.PhaseSpacePoint | None,
) -> tuple[hep.UfoModel | None, hep.PhaseSpacePoint | None]:
    return (model, point)


def _native_evaluator_array_contract(
    evaluator: NativeEvaluator,
    real_pts: NDArray[np.float64],
    complex_pts: NDArray[np.complex128],
) -> tuple[Any, Any]:
    return (evaluator.evaluate(real_pts), evaluator(complex_pts))


def test_py_typed_marker_and_public_annotations() -> None:
    assert (_PACKAGE_DIR / "py.typed").is_file()
    untyped: list[str] = []
    for path in sorted(_PACKAGE_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                if node.returns is None:
                    untyped.append(f"{path.name}:{node.lineno} {node.name} (return)")
                for arg in node.args.args + node.args.kwonlyargs:
                    if arg.arg not in ("self", "cls") and arg.annotation is None:
                        untyped.append(f"{path.name}:{node.lineno} {node.name}({arg.arg})")
    assert untyped == []


def test_dimension_free_matrix_typing() -> None:
    m, n = sr.dims("m n")
    x: sr.MatrixExpr = sr.MatrixSymbol("X", m, n)
    a: sr.MatrixExpr = sr.MatrixSymbol("A", m, m, spd=True)
    s = x @ x.T + a**2
    root = s**Fraction(1, 2)
    assert root.trace().gradient(x).equivalent(s**Fraction(-1, 2) @ x)
    proof = sr.ml.matrix_calc.prove_loewner(s**Fraction(-1, 2), a**-1)
    assert proof is not None
    assert proof._repr_html_()
    sym_eigs: tuple[Expr, Expr, Expr] = (
        sr.ml.matrix_calc.haar_symmetric_projector_sandwich_eigenvalues(Symbol("m"), Symbol("r"))
    )
    cross_eigs: tuple[Expr, Expr, Expr] = (
        sr.ml.matrix_calc.haar_symmetric_projector_cross_eigenvalues(
            Symbol("m"), Symbol("r"), [Symbol("l1")]
        )
    )
    skew_eigs: tuple[Expr, Expr, Expr] = (
        sr.ml.matrix_calc.haar_symmetric_skew_sylvester_eigenvalues(
            Symbol("m"), [Symbol("l1"), Symbol("l2")]
        )
    )
    skew_coeff: Expr = sr.ml.matrix_calc.haar_skew_sylvester_coefficient(
        Symbol("m"), Symbol("m"), [Symbol("l1"), Symbol("l2")], symmetric=True
    )
    assert len(sym_eigs) == len(cross_eigs) == len(skew_eigs) == 3
    assert skew_coeff.equals(skew_eigs[2])
    herm_eigs: tuple[Expr, Expr] = (
        sr.ml.matrix_calc.haar_hermitian_projector_sandwich_eigenvalues(Symbol("m"), Symbol("r"))
    )
    herm_cross: tuple[Expr, Expr] = (
        sr.ml.matrix_calc.haar_hermitian_projector_cross_eigenvalues(
            Symbol("m"), Symbol("r"), [Symbol("l1")]
        )
    )
    herm_skew: tuple[Expr, Expr] = (
        sr.ml.matrix_calc.haar_hermitian_skew_sylvester_eigenvalues(
            Symbol("m"), [Symbol("l1"), Symbol("l2")]
        )
    )
    formatted: str = format(sr.Float("0.25"), ".2f")
    assert len(herm_eigs) == len(herm_cross) == len(herm_skew) == 2
    assert formatted == "0.25"


def test_core_replace_multiple_and_second_order_ode_typing() -> None:
    x = Symbol("x")
    y = Symbol("y")
    expr = x**2 + y
    mapping: Mapping[Expr, Expr] = {x: y + 1}
    replaced_map = _expect_expr(expr.replace_multiple(mapping))
    replaced_pairs = _expect_expr(expr.replace_multiple([(x, y + 1)]))
    transformed = _expect_expr(Transformer().replace_multiple([(x, y + 1)]).apply(expr))
    assert replaced_map == replaced_pairs == transformed

    sol = sr.solve_second_order_ode_ivp(
        x,
        1,
        0,
        0,
        point=0,
        value=0,
        derivative=0,
        forcing=[{"polynomial": [2, 6, 12]}],
    )
    assert sol.verify()
    assert sol.expr == x**2 + x**3 + x**4
    general = sr.solve_second_order_ode(x, 1, 0, 1, forcing=[])
    assert general.verify()


def test_hep_type_aliases_flow_seeds_and_covariant_specializations() -> None:
    s = Symbol("s")
    family = hep.IntegralFamily.massless_bubble(s)
    series = hep.LaurentSeries(0, [1.0 + 0.0j])
    seed = hep.BoundarySeed(Fraction(1, 2), [series])
    bubble_seed = hep.equal_mass_bubble_seed(0.5, 1.0, 8j, 1)
    graph = hep.FeynmanGraph.massless_box(s, Symbol("t"))
    word = hep.HyperlogWord([0, 1])
    packed = _hep_type_annotations(family, seed, series, graph, word)
    assert packed[0] is family and bubble_seed.coordinate == 8j
    assert _hep_optional_model_types(None, None) == (None, None)

    int_spec: dict[str, int] = {"s": 1}
    frac_spec: dict[str, Fraction] = {"s": Fraction(1, 2)}
    cache = hep.IbpReductionCache()
    reduced = cache.reduce_with_cache(family, [(2, 1)], bounds=(3, 0), specialization=int_spec)
    assert (2, 1) in reduced["solutions"]
    cached = cache.lookup(family, (2, 1), specialization=int_spec)
    assert cached is not None
    reduced_frac = family.reduce([(2, 1)], r_max=3, s_max=0, specialization=frac_spec)
    u = Symbol("u")
    custom_family = hep.IntegralFamily.from_propagators(
        1,
        [[0, s / 2], [s / 2, 0]],
        [hep.Propagator([1], [0, 0], 0), hep.Propagator([1], [1 - u, 0], 0)],
        completion=[hep.Propagator([1], [0, 1], 0)],
        dimension="d",
    )
    assert custom_family.loop_count == 1 and custom_family.line_count == 3
    assert (2, 1) in reduced_frac


def test_sparse_ad_and_ipopt_numpy_array_typing() -> None:
    problem = sparse_ad.NlpProblem(
        ["x", "y"],
        "(x - 1)^2 + (y - 2)^2",
        ["x + y - 3"],
        ["x - 2"],
    )
    evaluator = problem.compile_numeric()
    adapter = interop.IpoptProblemAdapter(problem)
    x_vec: NDArray[np.float64] = np.array([1.0, 2.0], dtype=np.float64)
    lam_vec: NDArray[np.float64] = np.array([0.5, 0.25], dtype=np.float64)

    assert evaluator.objective(x_vec) == 0.0
    assert len(evaluator.gradient(x_vec)) == 2
    assert len(evaluator.constraints(x_vec)) == 2
    assert len(evaluator.jacobian_values(x_vec)) == 3
    assert len(evaluator.hessian_values(x_vec, lam_vec, 1.0)) >= 2
    assert adapter.objective(x_vec) == 0.0
    assert len(adapter.gradient(x_vec)) == 2
    assert len(adapter.constraints(x_vec)) == 2
    assert len(adapter.jacobian(x_vec)) == 3
    assert len(adapter.hessian(x_vec, lam_vec, 1.0)) >= 2

    _ = _native_evaluator_array_contract


def test_distributed_wire_and_mpi_map_typing() -> None:
    grid_bytes = numerics.NumericalIntegrator.continuous(1, 4).export_grid()
    grid_frame = _expect_bytes(distributed.encode_vegas_grid(grid_bytes))
    assert _expect_bytes(distributed.decode_vegas_grid(grid_frame)) == grid_bytes

    cache_bytes = hep.BoundaryCache().to_bytes()
    cache_frame = _expect_bytes(distributed.encode_boundary_cache(cache_bytes))
    assert _expect_bytes(distributed.decode_boundary_cache(cache_frame)) == cache_bytes

    comm = _SingleRankComm()
    items: list[int] | None = [1, 2, 3] if comm.Get_rank() == 0 else None
    mapped = distributed.mpi_map_ordered(comm, items, lambda v: v * v)
    assert mapped == [1, 4, 9]


def test_interop_hub_typing_surface() -> None:
    x = Symbol("x")
    form_text = interop.to_form_expr(x**2 + 1)
    assert interop.from_form_expr(form_text) == x**2 + 1

    circ = quantum.Circuit(1)
    circ.h(0)
    qasm = circ.to_openqasm3()
    assert quantum.Circuit.from_openqasm3(qasm).qubit_count == 1

    formula = verify.SmtFormula.gt(x, 0)
    smt = interop.export_smtlib2([formula], logic="QF_LRA")
    parsed_smt = interop.parse_smtlib2(smt)
    assert isinstance(parsed_smt, interop.SmtLib2Script)
    assert verify.SmtSolver(backend="nlsat").solve_smtlib2(smt).status == "sat"

    lp = interop.MpsLinearProgram(
        name="TINY",
        variables=[("x", 1.0, 0.0, None)],
        constraints=[("c1", "G", 2.0, [(0, 1.0)])],
    )
    assert interop.parse_mps(interop.export_mps(lp)).name == lp.name

    spice = "* RC\nV1 in 0 1\nR1 in out 1\nC1 out 0 1\n.end\n"
    netlist = circuits.Netlist.from_spice(spice)
    assert isinstance(netlist, circuits.SpiceNetlist)
    assert isinstance(netlist.to_spice(), str)

    urdf = """<robot name="arm">
      <link name="base"/>
      <link name="link1"><inertial><mass value="1"/><inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial></link>
      <joint name="j1" type="continuous"><parent link="base"/><child link="link1"/><origin xyz="0 0 0"/><axis xyz="0 0 1"/></joint>
    </robot>"""
    robot = interop.UrdfModel.from_xml(urdf)
    assert isinstance(robot, mechanics.UrdfModel)

    num_val = (x + 1).subs({x: 2}).to_float()
    assert isinstance(num_val, Float) and float(num_val) == 3.0


def test_string_namespace_types() -> None:
    algebra: sr.string.cft.OpeAlgebra = sr.string.cft.OpeAlgebra()
    field: sr.string.cft.Field = sr.string.cft.install_free_boson(algebra).field()
    coefficients: dict[int, sr.string.cft.Field] = algebra.ope(field, field)
    assert coefficients[2] == sr.string.cft.Field.one()

    model: sr.string.geometry.PicardFuchs = sr.string.geometry.PicardFuchs.quintic()
    period: list[Fraction] = model.fundamental_period(1)
    assert period == [Fraction(1), Fraction(120)]


def test_physics_namespace_types() -> None:
    classes: list[sr.condmat.symmetry.CrystalPointGroup] = sr.condmat.symmetry.CrystalPointGroup.all()
    assert len(classes) == 32

    rw: Expr = sr.gravity.bhpt.regge_wheeler(3, 1, 2, spin=2)
    assert rw == Fraction(4, 27)

    periods: sr.qft.seiberg_witten.Su2Periods = sr.qft.seiberg_witten.su2_periods(2)
    electric: list[Fraction] = periods.electric
    assert electric[0] == 1

    rmat: list[list[Expr]] = sr.statmech.integrable.VertexModel.Xxz.r_matrix()
    assert len(rmat) == 4

    chart: sr.continuum.fluids.Geometry = sr.continuum.fluids.Geometry.cartesian_3d("t", "x", "y", "z")
    assert chart is not None

    plane: sr.amo_optics.qoptics.PhasePlane = sr.amo_optics.qoptics.PhasePlane("x", "p")
    coords: tuple[Expr, Expr] = plane.coordinates
    assert len(coords) == 2


def test_ml_and_bio_namespace_types() -> None:
    graph: sr.ml.causal.Admg = sr.ml.causal.Admg(["y", "x", "z"], [("z", "x"), ("z", "y"), ("x", "y")])
    assert graph is not None

    model: sr.bio.phylogenetics.ReversibleDna = sr.bio.phylogenetics.DnaModel.jc69(rate=2).build()
    stationary: list[Expr] = model.stationary
    assert len(stationary) == 4


def test_ant_number_field_and_padic_types() -> None:
    field: sr.ant.NumberField = sr.ant.NumberField([-5, 0, 1])
    element: sr.ant.NumberFieldElement = field.generator
    norm: Fraction = element.norm()
    split: sr.ant.PrimeDecomposition = field.prime_decomposition(11)
    factors: list[tuple[int, int, int]] = split.factors
    assert isinstance(norm, Fraction) and norm == -5
    assert factors == [(1, 1, 11), (1, 1, 11)]

    q7: sr.ant.Qp = sr.ant.Qp(7)
    lifted: sr.ant.PadicNumber = q7.hensel_lift_root([-2, 0, 1], 3, 5)
    residue: int | None = lifted.unit_residue
    assert residue is not None and residue**2 % 7**5 == 2
    assert q7(0).unit_residue is None


def test_ant_elliptic_point_and_q_expansion_types() -> None:
    curve: sr.ant.EllipticCurveQ = sr.ant.EllipticCurveQ([0, 0, 0, -1, 0])
    point: tuple[Fraction, Fraction] | None = curve.add((1, 0), (0, 0))
    assert point == (-1, 0) and all(isinstance(coord, Fraction) for coord in point)
    assert curve.multiply((1, 0), 2) is None

    form: sr.ant.QExpansion = sr.ant.delta(4)
    coefficient: Fraction | None = form.coefficient(2)
    assert isinstance(coefficient, Fraction) and coefficient == -24
    assert form.coefficient(4) is None


def test_topology_chain_and_cohomology_types() -> None:
    projective: sr.topology.SimplicialComplex = sr.topology.SimplicialComplex.real_projective_plane()
    chains: sr.topology.CellularChains = projective.cellular_chains()
    boundary: tuple[int, int, list[int]] | None = chains.boundary_matrix(2)
    assert isinstance(boundary, tuple) and len(boundary[2]) == boundary[0] * boundary[1]
    assert chains.boundary_matrix(0) is None

    homology: sr.topology.HomologyGroup = sr.topology.integer_homology(chains, 1)
    torsion: list[int] = homology.torsion
    assert torsion == [2]
    ring: sr.topology.CohomologyRing = sr.topology.field_cohomology_ring(projective, prime=2)
    cup: list[int | Fraction] = ring.product(1, 0, 1, 0)
    assert cup == [1]


def test_topology_persistence_and_derived_functor_types() -> None:
    filtration: sr.topology.Filtration = sr.topology.Filtration.vietoris_rips([[0], [1]], 1, 1)
    persistence: sr.topology.PersistentHomology = sr.topology.persistent_homology(filtration)
    bars: list[tuple[int, float, float | None]] = persistence.barcode()
    assert bars == [(0, 0.0, 1.0), (0, 0.0, None)]
    assert isinstance(bars[0][1], float) and isinstance(bars[0][2], float)

    tor: sr.topology.ExtTorResult = sr.topology.tor(1, (1, 1, [4]), (1, 1, [6]))
    ext: sr.topology.ExtTorResult = sr.topology.ext_polynomial(1, (1, 1, [[-1, 1]]), (1, 0, []))
    assert (tor.ring, tor.invariant_factors) == ("Z", [2])
    assert ext.ring == "Q[x]"
    (factor,) = ext.invariant_factors
    assert isinstance(factor, list) and all(isinstance(c, Fraction) for c in factor)
    assert factor == [-1, 1]


def test_exact_normal_form_and_character_table_types() -> None:
    forms: tuple[list[list[int]], list[list[int]], list[list[int]]] = sr.algebra.smith_normal_form(
        [[2, 4], [6, 16]]
    )
    assert isinstance(forms, tuple) and forms[0] == [[2, 0], [0, 4]]
    group: sr.algebra.FiniteGroup = sr.algebra.FiniteGroup.symmetric(3)
    table: sr.algebra.CharacterTable = group.character_table()
    assert table.verify_row_orthogonality()


def test_pade_and_polyhedron_exact_scalar_types() -> None:
    approximant: sr.calculus.PadeApproximant = sr.calculus.pade_approximant([1, 1, Fraction(1, 2)], 1, 1)
    denominator: list[Expr] = approximant.denominator
    assert isinstance(denominator[1], Expr) and denominator[1] == sr.E(Fraction(-1, 2))

    triangle: sr.solvers.Polyhedron = sr.solvers.Polyhedron.from_halfspaces(
        2, [([-1, 0], 0), ([0, -1], 0), ([1, 1], 1)]
    )
    volume: Fraction = triangle.volume()
    assert isinstance(volume, Fraction) and volume == Fraction(1, 2)


def test_finite_element_and_stability_types() -> None:
    form: sr.pde.ReferenceForm = sr.pde.whitney_form(2, [0, 1])
    integral: Fraction = form.trace([0, 1]).integrate()
    interval: tuple[Fraction, Fraction | None] = sr.pde.cfl_interval("ftcs_heat")
    assert isinstance(integral, Fraction) and integral == 1
    assert isinstance(interval[0], Fraction) and interval == (0, Fraction(1, 2))


def test_markov_and_symplectic_expression_types() -> None:
    chain: sr.stats.MarkovChain = sr.stats.MarkovChain([[0, 1], [1, 0]])
    transition: list[list[Expr]] = chain.transition_matrix(2)
    assert isinstance(transition[0][0], Expr) and transition == [[sr.E(1), sr.E(0)], [sr.E(0), sr.E(1)]]

    form: sr.diffgeom.SymplecticForm = sr.diffgeom.SymplecticForm.canonical(sr.diffgeom.Chart(["q", "p"]))
    velocity: list[Expr] = form.hamiltonian_vector_field("(q^2+p^2)/2")
    assert velocity == [sr.E("p"), sr.E("-q")]


def test_temporal_counterexample_and_graph_matroid_types() -> None:
    model: sr.logic.temporal.KripkeStructure = sr.logic.temporal.KripkeStructure([[]], [0], [(0, 0)])
    atom: sr.logic.temporal.LtlFormula = sr.logic.temporal.LtlFormula.atom("p")
    lasso: sr.logic.temporal.Lasso | None = sr.logic.temporal.check_ltl(
        model, sr.logic.temporal.LtlFormula.eventually(atom)
    )
    assert lasso is not None and lasso.cycle == [0]

    graph: sr.tcs.graph.UndirectedGraph = sr.tcs.graph.UndirectedGraph(3, [(0, 1), (1, 2), (0, 2)])
    matroid: sr.tcs.matroid.Matroid = sr.tcs.matroid.Matroid.from_graph(graph)
    circuits_: list[list[int]] = matroid.circuits()
    assert circuits_ == [[0, 1, 2]]


def test_spectral_geom_types() -> None:
    tensor: sr.tcs.spectral_geom.WeightedHypergraphTensor = sr.tcs.spectral_geom.WeightedHypergraphTensor.triangle()
    objective: sr.tcs.spectral_geom.LinearSpectralExpr = tensor.to_linear_expr()
    line: sr.tcs.spectral_geom.PrimalLowerBoundCertificate = sr.tcs.spectral_geom.optimize_1d_exact(tensor)
    ratio: Fraction | None = line.exact_ratio
    ball: sr.RealBall = line.ratio_ball
    exact: Expr = objective.to_expr()
    assert isinstance(ratio, Fraction) and ratio == 2 and 2 in ball
    assert isinstance(exact, Expr)

    axioms = sr.tcs.spectral_geom.AxiomProfile.euclidean_triangle()
    result: sr.tcs.spectral_geom.LinearProofOutcome = sr.tcs.spectral_geom.prove_linear_bound_lp(objective, 2, axioms)
    certificate: sr.tcs.spectral_geom.DualLpCertificate | None = result.certificate
    assert certificate is not None and certificate.tight_lp_bound == Fraction(2)

    cat0 = sr.tcs.spectral_geom.AxiomProfile.cat0_metric()
    metric: sr.tcs.spectral_geom.NonlinearMetricCertificate | None = (
        sr.tcs.spectral_geom.prove_quadratic_cat0_inequality_sos(4, "d_0_1^2", cat0)
    )
    assert metric is not None
    target: sr.Polynomial = metric.target_nonnegative
    proof: sr.verify.ProofCertificate | None = metric.to_proof_certificate()
    assert target.to_expr() == sr.E("d_0_1^2") and proof is not None
    assert sr.verify.verify_certificate(proof).kind == "positivstellensatz_sos"


def test_coding_and_positive_geometry_types() -> None:
    code: sr.crypto.ReedMullerCode = sr.crypto.ReedMullerCode(1, 3)
    distance: int = code.minimum_distance
    assert distance == 4

    point: hep.GrassmannianPoint = hep.GrassmannianPoint([[1, 1, 1], [0, 1, 2]])
    minor: Fraction | None = point.plucker_minor([0, 2])
    assert isinstance(minor, Fraction) and minor == 2
    assert point.plucker_minor([0, 3]) is None


def test_round5_dx_and_cad_typing_contracts() -> None:
    x, y = sr.symbols("x y", positive=True)
    q = sr.Q(3, 5)
    num_q: int = q.numerator
    den_q: int = q.denominator
    assert (num_q, den_q) == (3, 5)
    assert float(q) == 0.6 and abs(-q) == q

    f = (x**2 + 1) / (y + 1)
    n, d = sr.fraction(f)
    assert n == sr.numer(f) and d == sr.denom(f)
    assert f.as_numer_denom() == (n, d)
    assert f.subs(x, 2).subs(y=1) == sr.Q(5, 2)
    assert sr.subs(x + y, x, 1) == 1 + y
    assert sr.diff(x**2 * y**3, x, y) == 6 * x * y**2
    assert (x**2 * y**3).diff(x, 2, y, 1).equals(6 * y**2)
    assert sr.expand_log(sr.log(1 / x)).equals(-sr.log(x))
    assert (x + 1).simplify_full().equals(1 + x)

    sols_dict: list[dict[Expr, Expr | sr.RealRoot]] = sr.solve(x**2 - 4, x, dict=True)
    sols_flat = sr.solve(x**2 - 4, x, dict=False)
    assert len(sols_dict) == 1 and sols_flat == [sr.E(2)]

    formula: sr.Formula = sr.And(sr.between(x, 0, 2), sr.Or(x > 0, sr.Not(x < 0)))
    eqv: sr.Formula = sr.iff(x > 0, y > 0)
    decision = sr.exists(x, sr.And(x > 0, sr.Min(x, 2) <= sr.Max(x, 1))).decide()
    witness: dict[str, sr.real_geometry.RealAlgebraic] | None = decision.witness
    cex: dict[str, sr.real_geometry.RealAlgebraic] | None = decision.counterexample
    assert decision.is_true and witness is not None and cex is None
    assert isinstance(float(witness["x"]), float)
    assert isinstance(formula, sr.Formula) and isinstance(eqv, sr.Formula)

    m = sr.Matrix([[1, x], [x, x**2]])
    col0: sr.Matrix = m[:, 0]
    row0: sr.Matrix = m[0, :]
    scaled: sr.Matrix = m / (1 + x)
    total = sum([m, sr.Matrix.ones(2, 2)])
    mapped: sr.Matrix = m.applyfunc(lambda entry: entry + 1)
    assert col0.shape == (2, 1) and row0.shape == (1, 2)
    assert isinstance(total, sr.Matrix) and total.shape == (2, 2)
    assert scaled.shape == (2, 2) and mapped.shape == (2, 2)
    assert isinstance(m.norm(), Expr) and isinstance(col0.dot(col0), Expr)


def test_intrinsic_topological_order_types() -> None:
    limits: sr.condmat.topological_order.TopologicalOrderLimits = (
        sr.condmat.topological_order.TopologicalOrderLimits(max_rank=4)
    )
    ring: sr.condmat.topological_order.FusionRing = sr.condmat.topological_order.zn_fusion_ring(2)
    f_symbols: dict[tuple[int, int, int, int, int, int], Fraction] = {
        (1, 1, 1, 1, 0, 0): Fraction(1)
    }
    category = sr.condmat.topological_order.FusionCategory(ring, f_symbols, verify=True)
    categories: list[sr.condmat.topological_order.FusionCategory] = (
        sr.condmat.topological_order.solve_pentagon(ring, limits=limits)
    )
    block: tuple[list[int], list[int], list[list[Expr]]] = categories[0].f_matrix(1, 1, 1, 1)
    same: sr.condmat.topological_order.GaugeEquivalenceResult = category.check_gauge_equivalence(
        category
    )
    witness: dict[tuple[int, int, int], Expr] | None = same.gauge_factors
    assert witness is not None and category.apply_gauge(witness).verify_pentagon().is_valid()
    assert block[2][0][0] ** 2 == 1

    k: sr.condmat.topological_order.KMatrix = sr.condmat.topological_order.laughlin_k_matrix(3)
    inverse: list[list[Fraction]] = k.inverse()
    charge: Fraction | None = k.anyon_charge([1])
    assert charge == inverse[0][0] == Fraction(1, 3)

    braided: sr.condmat.topological_order.BraidedCategory = (
        sr.condmat.topological_order.semion_category()
    )
    data: sr.condmat.topological_order.ModularData = braided.modular_data()
    central_charge: Fraction | None = data.chiral_central_charge_mod_8
    twists: list[Expr] = data.t_diagonal
    assert central_charge == Fraction(1) and len(twists) == 2

    graph = sr.condmat.topological_order.TrivalentGraph.torus_minimal()
    lattice = sr.condmat.topological_order.StringNetModel(categories[0], graph, limits=limits)
    projector: sr.condmat.topological_order.ExactOperator = lattice.ground_state_projector()
    entry: Expr | None = projector.entry(0, 0)
    assert entry is not None

    tube = sr.condmat.topological_order.TubeAlgebra(categories[0], limits=limits)
    center: sr.condmat.topological_order.DrinfeldCenter = tube.drinfeld_center()
    anyons: list[sr.condmat.topological_order.EmergentAnyon] = center.anyons
    flux: list[tuple[int, int]] = anyons[0].flux_support
    assert flux and center.rank == 4
