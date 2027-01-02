"""Static and runtime typing contract regressions for public `symrs` APIs.

Checked by both `ty check` (including `--python-version 3.9`) and `pytest`.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Hashable, Mapping
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING and sys.version_info >= (3, 11):
    from typing import assert_type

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

    sol = sr.dsolve(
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
    general = sr.dsolve(x, 1, 0, 1, forcing=[])
    assert general.verify()


def test_optional_partition_limits() -> None:
    count: int = sr.partition_number(4, max_n=4)
    parts: list[list[int]] = sr.integer_partitions(4, max_n=4, max_partitions=count)
    assert len(parts) == count == 5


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
    result: hep.IbpReductionResult = family.reduce_result(
        [(2, 1)], bounds=(1, 0), specialization=int_spec
    )
    kind: str = result.certification_kind
    exact: bool = result.is_exact_certified
    probes: int | None = result.verification_probes
    assert (kind, exact, probes) == ("exact", True, None)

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

    num_val: Float = Float((x + 1).subs({x: 2}))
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

    psi: sr.qft.hilbert.FieldKind = sr.qft.hilbert.FieldKind.gravitino_curvature(
        sr.qft.hilbert.Chirality.Left
    )
    weights: tuple[int, int] = psi.lorentz_highest_weights(1)
    assert weights == (4, 1)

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
    group: sr.ant.GaloisGroup = sr.ant.galois_group([30, -36, -54, -12, 0, 0, 1])
    assert group.order == 12 and group.name == "D6"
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
    source: str = interop.export_proof_lean4(proof)
    assert source == sr.verify.export_lean4(proof)


def test_coding_and_positive_geometry_types() -> None:
    code: sr.crypto.ReedMullerCode = sr.crypto.ReedMullerCode(1, 3)
    distance: int = code.minimum_distance
    assert distance == 4

    point: hep.GrassmannianPoint = hep.GrassmannianPoint([[1, 1, 1], [0, 1, 2]])
    minor: Fraction | None = point.plucker_minor([0, 2])
    assert isinstance(minor, Fraction) and minor == 2
    assert point.plucker_minor([0, 3]) is None


def test_single_symbol_and_group_types() -> None:
    x: sr.Symbol = sr.S("x")
    y: sr.Symbol = sr.S("y")
    pair: tuple[sr.Symbol, sr.Symbol] = sr.S("x", "y")
    triple: tuple[sr.Symbol, sr.Symbol, sr.Symbol] = sr.S("x", "y", "z")
    assert pair == triple[:2] == (x, y) == sr.symbols("x y")
    assert sr.symbols("x y", "z") == triple
    res: sr.Expr = sr.resultant(x**2 + 1, x + 1, x)
    compiled: sr.CompiledExpr = res.compile([x])
    assert res == 2 and isinstance(compiled, sr.CompiledExpr)
    (alpha,) = sr.symbols("alpha")
    assert alpha == sr.Symbol("alpha")


def test_rational_batch_types() -> None:
    x = sr.Symbol("x")
    texts = ["(x^2-1)/(x-1)", "1/x"]
    batch: list[sr.RationalPolynomial] = sr.RationalPolynomial.parse_batch(texts, [x])
    same: list[sr.RationalPolynomial] = sr.batch_parse_rational_polynomial(iter(texts), ["x"])
    assert batch == same and batch[0].to_expr() == x + 1


def test_native_numeric_and_polynomial_types() -> None:
    x = sr.Symbol("x")
    array: NDArray[np.float64] = x.evaluator([x]).evaluate(np.array([[2.0]]))
    assert array.shape == (1, 1) and array[0, 0] == 2
    if TYPE_CHECKING and sys.version_info >= (3, 11):
        ev = x.evaluator([x])
        assert_type(sr.Evaluator(x + 1, [x]), sr.Evaluator)
        assert_type(sr.Evaluator([x, x**2], [x]), sr.Evaluator)
        assert_type(sr.factor(x**2 - 2, extension=sr.sqrt(2)), sr.Expr)
        assert_type(sr.factor(x**2 - 2, extension=iter([sr.sqrt(2)])), sr.Expr)
        assert_type(sr.apart(1 / x, [x, "y"]), sr.Expr)
        assert_type((1 / x).apart(iter([x])), sr.Expr)
        assert_type(sr.residue(1 / x, x, sr.oo), sr.Expr)
        assert_type(sr.special.atanh(x), sr.Expr)
        assert_type(sr.interop.parse_mathematica("Sin[x]"), sr.Expr)
        assert_type(ev.without_domain_checks(), sr.Evaluator)
        assert_type(ev.native_compile(domain_checks="runtime"), NativeEvaluator)
        assert_type(ev.compile("f", "f.c", "f.so", domain_checks="strict"), NativeEvaluator)
    root: sr.ComplexFloat = sr.AlgebraicRoot([-2, 0, 1], 1).evaluate({})
    assert root.decimal_digits == 32
    assert sr.groebner(["2*x+2"], [x]) == [x + 1]


def test_certified_polynomial_evaluation_typing_contract() -> None:
    x, y = sr.S("x", "y")
    p: sr.Polynomial = (x**2 - y).to_polynomial([x, y])
    value: sr.RealBall = sr.evaluate_ball(p, {x: sr.RealBall(2), y: sr.RealBall(1)})
    assert 3 in value


def test_exact_mixed_balls_and_flow_types() -> None:
    x, eps = sr.S("x", "eps")
    scalar = Fraction(1, 36)
    interval: sr.RealBall = 2 * sr.RealBall(3) - scalar
    z: sr.ComplexBall = interval / sr.ComplexBall.from_exact(1) + scalar
    assert (6 - z).contains(0)
    assert (scalar / interval).precision == (interval * z).precision
    assert sr.RealBall(3).zeta().overlaps(sr.evaluate_ball(sr.zeta(3)))
    assert sr.ComplexBall.from_exact(2).zeta().imaginary.contains(0)
    system = hep.DifferentialEquationSystem.from_matrix(x, eps, sr.M([[eps / (x - scalar)]]))
    assert system.gauge_transform(sr.M.identity(1)).canonicalize().spectator_map == {}
    multi = hep.MultiParameterDifferentialEquation.from_matrices([x], eps, [sr.M([[1]])])
    assert multi.project(x).matrix == [[1]]
    solver = hep.MpIntegralEvaluator(system, 96, hep.EvaluationOptions(epsilon_order=0))
    entry: sr.ComplexBall = solver.evaluate_frobenius_matrix(scalar, ("1/18", 0))[0][0][0]
    assert entry.contains(1)
    operator = hep.PicardFuchsOperator(x, [sr.sqrt(3), 0, 1])
    assert operator.order == 2
    poles: list[sr.Expr] = operator.singular_points()
    assert poles == []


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
    assert (x + 1).simplify(full=True).equals(1 + x)
    assert sr.Matrix([[x]]).simplify(sr.Assumptions(), full=True) == sr.Matrix([[x]])
    assert sr.parse("Sin[x]", mode=sr.ParseMode.Mathematica) == sr.sin(sr.S("x"))

    sols_dict: list[dict[Expr, Expr | sr.RealRoot]] = sr.solve(x**2 - 4, x)
    sols_flat: list[Expr | sr.RealRoot] = sr.solve(x**2 - 4, x, values=True)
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
    inverse_power: sr.Matrix = sr.Matrix.identity(2)**-2
    u, v, w = sr.symbols("u v w")
    resultant: Expr = sr.macaulay_resultant([u, v * w], [u, w])
    assert inverse_power == sr.Matrix.identity(2) and resultant == v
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


def test_richcmp_equality_and_ordering_types() -> None:
    zero_expr: Expr = sr.E("0")
    half_expr: Expr = sr.Q(1, 2)
    f_val = Float("1.5")
    c_val = sr.ComplexFloat(1, imag=2)
    poly = sr.polynomial("x^2 - 1", ["x"])
    rpoly = sr.RationalPolynomial(poly, sr.polynomial("x - 1", ["x"]))
    ext = sr.AlgebraicExtension([-2, 0, 1], sr.sqrt(2))
    mat = sr.Matrix([[1, 0], [0, 1]])
    attrs = sr.SymbolAttributes(["real", "positive"])
    mom = hep.Momentum("p1")
    ten = hep.Tensor.metric("mu", "nu")
    col = hep.Color.delta("fund", "i", "j")

    eq_expr_int = zero_expr == 0
    eq_int_expr = 0 == zero_expr  # noqa: SIM300
    ne_expr_int = zero_expr != 1
    eq_expr_frac = half_expr == Fraction(1, 2)
    eq_float = f_val == 1.5
    lt_float = f_val < 2
    le_float = f_val <= Fraction(3, 2)
    gt_float = f_val > 1
    ge_float = f_val >= 1.5
    eq_complex = c_val == 1 + 2j
    eq_mom = mom == "p1"
    eq_ten = ten == 0
    eq_col = col == 0
    eq_poly = poly == poly
    eq_rpoly = rpoly == rpoly
    eq_ext = ext == ext
    eq_mat = mat == mat
    eq_attrs = attrs == attrs

    if TYPE_CHECKING and sys.version_info >= (3, 11):
        # Guards against missing __eq__ stubs collapsing comparisons to Literal[False]
        # and marking subsequent user/notebook code as unreachable in ty.
        assert_type(eq_expr_int, bool)
        assert_type(eq_int_expr, bool)
        assert_type(ne_expr_int, bool)
        assert_type(eq_expr_frac, bool)
        assert_type(eq_float, bool)
        assert_type(lt_float, bool)
        assert_type(le_float, bool)
        assert_type(gt_float, bool)
        assert_type(ge_float, bool)
        assert_type(eq_complex, bool)
        assert_type(eq_mom, bool)
        assert_type(eq_ten, bool)
        assert_type(eq_col, bool)
        assert_type(eq_poly, bool)
        assert_type(eq_rpoly, bool)
        assert_type(eq_ext, bool)
        assert_type(eq_mat, bool)
        assert_type(eq_attrs, bool)

    assert eq_expr_int and eq_int_expr and ne_expr_int and eq_expr_frac
    assert eq_float and lt_float and le_float and gt_float and ge_float
    assert eq_complex and eq_mom and not eq_ten and not eq_col
    assert eq_poly and eq_rpoly and eq_ext and eq_mat and eq_attrs
    hashables: tuple[Hashable, ...] = (zero_expr, f_val, poly, rpoly)
    assert all(isinstance(hash(item), int) for item in hashables)


def test_redesigned_v010_clean_return_types() -> None:
    dyn_name: str = "Nc"
    eps: Symbol = sr.S("eps")
    nc: Symbol = sr.S(dyn_name)
    pair: tuple[Symbol, Symbol] = sr.S("p", "q")
    group: tuple[Symbol, ...] = sr.symbols("a b c")
    (single,) = sr.symbols("alpha")
    assert eps == Symbol('eps') and nc == Symbol('Nc') and len(pair) == 2
    assert len(group) == 3 and single == Symbol('alpha')

    x = sr.S("x")
    approx_expr: Expr = (sr.pi + x).evalf(20)
    real_val: Float = Float(sr.pi, 30)
    complex_val: sr.ComplexFloat = sr.ComplexFloat(1 + 2 * sr.I, 20)
    assert isinstance(approx_expr, Expr) and float(real_val) > 3.14 and complex_val == 1 + 2j

    fin_lim: sr.LimitResult = sr.limit(sr.sin(x) / x, x, 0)
    inf_lim: sr.LimitResult = (1 / x**2).limit(x, 0)
    fin_expr: Expr = fin_lim.value
    opt_expr: Expr | None = inf_lim.expr
    assert fin_lim.is_finite and fin_expr == 1 and fin_lim == 1
    assert inf_lim.is_positive_infinity and opt_expr is None and inf_lim > 0
    assert fin_lim._repr_latex_() and inf_lim._repr_latex_()

    anti: Expr = sr.integrate(x**2, x)
    definite: Expr = sr.integrate(x**2, (x, 0, 1))
    decision: sr.RischResult = sr.risch(x**2, x, special=True)
    assert anti == x**3 / 3 and definite == Fraction(1, 3) and decision.antiderivative == anti

    lp: sr.LinearProgramSolution = sr.solve_linear_program([[1, 1]], [3], [2, 1])
    assert lp.is_optimal and lp.status == 'optimal' and lp.objective_value == Fraction(6, 1)
    assert lp.primal == [Fraction(3, 1), Fraction(0, 1)] and lp._repr_html_()

    u, v = sr.S("u", "v")
    red: hep.LinearReducibilityReport = hep.find_linear_integration_order([u + (v + 1) * (v + 2)], [v, u])
    assert red.reducible and red.order == [u, v] and red._repr_html_()
    g_red: hep.LinearReducibilityReport = hep.FeynmanGraph.massless_box(u, v).linear_reducibility()
    assert isinstance(g_red, hep.LinearReducibilityReport) and g_red._repr_html_()

    if TYPE_CHECKING and sys.version_info >= (3, 11):
        assert_type(eps, Symbol)
        assert_type(nc, Symbol)
        assert_type(approx_expr, Expr)
        assert_type(sr.pi.evalf(digits=25), Expr)
        assert_type((x + 1).evalf({x: 2}), float | complex | sr.ComplexFloat)
        assert_type((x + 1).evalf({x: 2}, digits=50), sr.ComplexFloat)
        assert_type(float(sr.pi), float)
        assert_type(complex(sr.I), complex)
        assert_type(real_val, Float)
        assert_type(real_val.as_rational(), Fraction)
        assert_type(approx_expr.as_rational(), Fraction | None)
        assert_type(complex_val, sr.ComplexFloat)
        assert_type(fin_lim, sr.LimitResult)
        assert_type(anti, Expr)
        assert_type(decision, sr.RischResult)
        assert_type(lp, sr.LinearProgramSolution)
        assert_type(red, hep.LinearReducibilityReport)


if TYPE_CHECKING and sys.version_info >= (3, 11):
    def _solver_types(x: Expr, flag: bool) -> None:
        from symrs import holonomic

        assert_type(sr.solve(x, x, values=True), list[Expr | sr.RealRoot])
        assert_type(sr.solve(x, x), list[dict[Expr, Expr | sr.RealRoot]])
        assert_type(sr.radical_roots(x**2 - 1, x), list[tuple[Expr, int]] | None)
        assert_type(sr.rsolve([-2, 1], 0, x), sr.LinearRecurrenceSolution)
        assert_type(sr.rsolve(x + 1, -2, 0, x, a0=1), sr.FirstOrderRecurrenceSolution)
        assert_type(sr.dsolve(x, "y", 1, 0), sr.OdeSolution)
        assert_type(sr.dsolve(x, 1, 0, 1), sr.SecondOrderOdeSolution)
        assert_type(sr.dsolve([0, 0, 1], 0, "y", x), sr.NthOrderOdeSolution)
        assert_type(sr.ode_series([0, 0, 1], x, 0, 3), sr.OdePowerSeriesSolution)
        assert_type(sr.kovacic(0, -x, x), sr.KovacicResult)
        assert_type(sr.lie_solve(1, x, "y"), sr.LieFirstIntegral)
        assert_type(sr.dsolve_system([[1]], x, 0, [1]), sr.LinearOdeSystemSolution)
        assert_type(sr.pdsolve(x, "t", "u", 2, 1, 0, 3, 1), sr.PdeSolution)
        assert_type(holonomic.diagonal(1, radicand="1-x-y"), holonomic.HolonomicFunction)
        assert_type(holonomic.diagonal(1, [x, "y", "z"]), holonomic.HolonomicFunction)
        assert_type(
            holonomic.diagonal(1, variables=[x, "y"], certificate=True),
            holonomic.MultivariateDiagonalCertificate,
        )
        assert_type(
            holonomic.diagonal(1, x, "y", certificate=flag),
            holonomic.HolonomicFunction | holonomic.MultivariateDiagonalCertificate,
        )

    def _scoped_api_types(x: Expr, proof: dict[str, object]) -> None:
        assert_type(sr.Q("3/4"), Expr)
        assert_type(sr.Q(Fraction(3, 5)), Expr)
        with sr.timeout(1) as scope, sr.assuming(x > 0) as facts:
            assert_type(scope, sr.CancelScope)
            assert_type(facts, sr.Assumptions)
            assert_type(sr.radical_roots([x, 1, 0, 1], facts), list[tuple[Expr, int]] | None)
        assert_type(sr.minimal_polynomial(sr.sqrt(2), x), Expr)
        assert_type(sr.integrate_by_parts(x, 1, x), Expr)
        assert_type(sr.substitute_integral(x, x, x**2, "u"), Expr)
        assert_type(sr.init_printing(max_display_chars=None, max_matrix_dim=16), bool)
        assert_type(x.latex(), str)
        assert_type(x._repr_html_(), str | None)
        frame = interop.StreamEncoder().encode_expr(x)
        assert_type(frame, bytes)
        assert_type(interop.StreamDecoder().decode_expr(frame), Expr)
        assert_type(interop.parse_fplll(interop.export_fplll([[1]])), list[list[int]])
        assert_type(interop.parse_normaliz(interop.export_normaliz("cone", [[1]])), tuple[str, list[list[int]]])
        assert_type(interop.parse_polymake(interop.export_polymake("cone", [[1]])), tuple[str, list[list[int]]])
        assert_type(interop.parse_solver_problem(interop.export_solver_problem(proof)), dict[str, object])
        assert_type(interop.parse_solver_solution(proof, "{}"), dict[str, object])
        assert_type(interop.parse_proof_witness(interop.export_proof_witness(proof)), dict[str, object])
        assert_type(interop.export_proof_lean4(proof), str)

    def _sos_api_types(x: Expr) -> None:
        assert_type(sr.real_geometry.cad([x], [x]), sr.real_geometry.CadTree)
        assert_type(sr.real_geometry.decompose_sos(x**2), verify.SosCertificate | None)
        assert_type(sr.real_geometry.SosCertificate.from_gram([x], [[1]], [[1]]), verify.SosCertificate | None)
        assert_type(verify.decompose_sos(x**2), verify.SosCertificate | None)
        assert_type(verify.decompose_sos(sr.M([[x]])), verify.SosCertificate | None)
        rows = [[x.to_polynomial()]]
        cert = verify.decompose_sos(target=rows)
        assert_type(cert, verify.SosCertificate | None)
        if cert is not None:
            assert_type(cert.verify(rows), bool)
            assert_type(verify.ProofCertificate.from_sos(rows, cert), verify.ProofCertificate)

    def _dimensional_api_types() -> None:
        from symrs import ml, tensor_ir, units

        assert_type(units.DIMENSIONLESS, units.Dimension)
        assert_type(units.LENGTH, units.Dimension)
        assert_type(units.MASS, units.Dimension)
        assert_type(units.TIME, units.Dimension)
        assert_type(units.CURRENT, units.Dimension)
        assert_type(units.TEMPERATURE, units.Dimension)
        assert_type(units.AMOUNT, units.Dimension)
        assert_type(units.LUMINOUS_INTENSITY, units.Dimension)
        assert_type(units.AREA, units.Dimension)
        assert_type(units.VOLUME, units.Dimension)
        assert_type(units.SPEED, units.Dimension)
        assert_type(units.ACCELERATION, units.Dimension)
        assert_type(units.FORCE, units.Dimension)
        assert_type(units.ENERGY, units.Dimension)
        assert_type(units.POWER, units.Dimension)
        assert_type(units.PRESSURE, units.Dimension)
        assert_type(units.FREQUENCY, units.Dimension)
        assert_type(units.VISCOSITY, units.Dimension)
        env = units.DimensionEnv({"x": units.LENGTH})
        assert_type(units.infer_dimension(sr.S("x"), env).resolved(), units.Dimension)
        assert_type(units.buckingham_pi([(sr.S("x"), units.LENGTH)]), list[units.PiGroup])
        assert_type(units.codata("c"), units.Quantity | None)
        assert_type(units.codata("G", uncertainty=True), units.Quantity | None)
        equation = sr.Eq(sr.S("x"))
        scales = [units.CharacteristicScale("x", "y", "X")]
        assert_type(units.nondimensionalize(equation, scales, env, "X"), Expr)
        assert_type(units.nondimensionalize([equation], scales, env, "X"), list[Expr])
        assert_type(units.nondimensionalize([(equation, "X")], scales, env), list[Expr])
        n = tensor_ir.DimExpr.named("n")
        x = tensor_ir.TensorExpr.variable("X", [n, 2])
        bindings = tensor_ir.TensorBindings({"n": 2})
        bindings.bind(x, [1, 2, 3, 4])
        assert_type(bindings.evaluate(x.squared_norm().gradient(x)), list[Expr])
        assert_type(ml.categorical_cross_entropy(x, x, 1), tensor_ir.TensorExpr)

    def _model_api_types() -> None:
        from symrs import amo_optics, ode, pde, tensor

        assert_type(mechanics.LieGroup.So3.exp(), sparse_ad.StageProgram)
        stage = sparse_ad.StageMap(["x"], ["x**2"], [(0, 1)], 3, 3)
        assert_type(stage.compile(), sparse_ad.StageProgram)
        dae = mechanics.DaeSystem(["dx + x"], [["x", "dx"]])
        assert_type(dae.reduce_at({"x": 1.0}), mechanics.IndexOneDae)
        mesh = sparse_ad.SimplexMesh([[0.0], [1.0]], [[0, 1]])
        form = sparse_ad.WeakForm(1, [((0, 0), (0, 0), 1)])
        assert_type(sparse_ad.FemAssembly.compile(mesh, ["x"], form).assemble(), sparse_ad.LinearSystem)
        jet = pde.FieldJetSpace(["x"], ["u"], 1)
        system = pde.JetSystem(jet, [(jet.coordinate(0, [1]), 0)])
        assert_type(system.point_determining(["X", "U"]), pde.DeterminingSystem)
        ring = ode.DifferentialRing(["x"], ["u"])
        assert_type(ode.rifsimp(ring, ["u"]), ode.ThomasDecomposition)
        assert_type(ode.rosenfeld_groebner(ring, ["u"]).contains("u"), bool)
        assert_type(ode.super_reduce([[0]], "x"), ode.MoserReduction)
        assert_type(tensor.CovariantExpr([]).meld(), tensor.CovariantExpr)
        net = amo_optics.manybody.Network(["occupied"], 1, [("A", [0])])
        assert_type(net.plan([2])[0], int)
        assert_type(amo_optics.manybody.wick(net, [])[0][1], amo_optics.manybody.Network)


def test_all_native_pyclasses_have_stub_dunder_parity() -> None:
    import inspect
    import types

    from symrs import _symrs

    visited_mods: set[int] = set()
    native_classes: dict[tuple[str, str], type[Any]] = {}
    stdlib_skip = {
        "builtins", "sys", "os", "math", "typing", "collections", "fractions",
        "decimal", "itertools", "functools", "operator", "re", "json",
        "dataclasses", "enum", "abc", "contextlib", "importlib", "inspect", "types",
    }

    def walk_module(mod: types.ModuleType) -> None:
        if id(mod) in visited_mods:
            return
        visited_mods.add(id(mod))
        for attr_name in dir(mod):
            try:
                val = getattr(mod, attr_name)
            except Exception:
                continue
            if isinstance(val, types.ModuleType):
                file_attr = getattr(val, "__file__", None)
                mname = getattr(val, "__name__", "")
                if (file_attr is None or "symrs" in str(file_attr) or mname.startswith("symrs")) and mname not in stdlib_skip:
                    walk_module(val)
            elif isinstance(val, type):
                mname = getattr(val, "__module__", "")
                cname = val.__name__
                if cname.startswith("_") or mname == "builtins":
                    continue
                try:
                    inspect.getfile(val)
                    continue
                except TypeError:
                    pass
                if mname.startswith("symrs") or mname.startswith("_") or mname in ("hep", "ant", "topology"):
                    native_classes[(mname, cname)] = val

    walk_module(_symrs)
    for sub in sr._LAZY_SUBMODULES:
        if sub == "sympy_bridge":
            continue
        walk_module(getattr(sr, sub))

    explicit_map: dict[tuple[str, str], tuple[str, str]] = {
        ("symrs.commutative", "HilbertSeries"): ("_domain_stubs.pyi", "HilbertSeries"),
        ("symrs.diffgeom", "Index"): ("_domain_stubs.pyi", "Index"),
        ("symrs.diffgeom", "SignedPermutation"): ("_domain_stubs.pyi", "SignedPermutation"),
        ("symrs.lie", "Irrep"): ("_domain_stubs.pyi", "Irrep"),
        ("symrs.mechanics", "Rotation"): ("_domain_stubs.pyi", "Rotation"),
        ("symrs.stats", "MarkovChain"): ("_domain_stubs.pyi", "MarkovChain"),
        ("symrs.verify", "Transition"): ("_domain_stubs.pyi", "Transition"),
        ("symrs.ode", "CharacteristicSet"): ("_math_ext_stubs.pyi", "CharacteristicSet"),
        ("symrs.real_geometry", "CharacteristicSet"): ("_domain_stubs.pyi", "CharacteristicSet"),
    }

    by_short_name: dict[str, list[tuple[str, str, set[str]]]] = {}
    by_key: dict[tuple[str, str], set[str]] = {}
    for pyi in sorted(_PACKAGE_DIR.glob("*.pyi")):
        tree = ast.parse(pyi.read_text(encoding="utf-8"), filename=str(pyi))

        def visit_body(body: list[ast.stmt], fname: str, prefix: str = "") -> None:
            for node in body:
                if isinstance(node, ast.ClassDef):
                    qn = f"{prefix}.{node.name}" if prefix else node.name
                    dunders = {item.name for item in node.body if isinstance(item, ast.FunctionDef)}
                    by_short_name.setdefault(node.name, []).append((fname, qn, dunders))
                    by_key[(fname, qn)] = dunders
                    visit_body(node.body, fname, qn)

        visit_body(tree.body, pyi.name)

    missing: list[str] = []
    for (mod, cname), cls in sorted(native_classes.items()):
        if (mod, cname) in explicit_map:
            stub_dunders = by_key.get(explicit_map[(mod, cname)])
        else:
            cands = by_short_name.get(cname, [])
            if not cands:
                continue
            if len(cands) == 1:
                stub_dunders = cands[0][2]
            else:
                parts = [p.lstrip("_") for p in mod.replace("symrs._symrs", "symrs").split(".") if p and p != "symrs"]
                scored = sorted(
                    (
                        (
                            sum(3 for p in parts if p.lower() in f"{fname}:{qn}".lower())
                            + (5 if not parts and fname == "_symrs.pyi" and "." not in qn else 0),
                            dunders,
                        )
                        for fname, qn, dunders in cands
                    ),
                    key=lambda item: item[0],
                    reverse=True,
                )
                stub_dunders = scored[0][1] if scored[0][0] > scored[1][0] else None
        if stub_dunders is None:
            continue
        cls_dict = cls.__dict__
        required: list[str] = []
        if "__eq__" in cls_dict:
            required.extend(["__eq__", "__ne__"])
        if "__hash__" in cls_dict and cls.__hash__ is not None:
            required.append("__hash__")
        for display_dunder in ("_repr_latex_", "_repr_html_", "_repr_svg_"):
            if display_dunder in cls_dict:
                required.append(display_dunder)
        absent = [m for m in required if m not in stub_dunders]
        if absent:
            missing.append(f"{mod}.{cname}: missing {absent}")
    assert missing == [], '\n'.join(missing)
