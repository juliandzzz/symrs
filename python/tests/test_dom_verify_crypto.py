"""Integration tests for exact verification and cryptography domain facades."""

from fractions import Fraction

import pytest
from symrs import E, Expr, crypto, verify
from symrs.real_geometry import Eq as RealEq


@pytest.mark.parametrize("solver_type", [verify.SmtSolver, verify.NlsatSolver])
def test_configurable_solver_certifies_a_shared_algebraic_witness(solver_type):
    solver = solver_type()
    formulas = [RealEq("x**2", 2), verify.Gt("x", 0)]

    result = solver.solve_all(iter(formulas))

    assert result.status == "sat"
    assert result.conflicts == []
    assert result.model is not None
    assert all(result.model.satisfies(formula) for formula in formulas)
    witness = result.model.real("x")
    assert witness is not None
    witness.verify_certificate()


def test_nlsat_reports_a_recheckable_learned_clause():
    solver = verify.NlsatSolver()
    formulas = [verify.Eq("b", 0), verify.Eq("c", 0), verify.Le("a**2+d**2+1", 0)]

    result = solver.solve_all(formulas)

    assert result.is_unsat and result.model is None and result.reason is None
    (conflict,) = result.conflicts
    assert isinstance(conflict, verify.NlsatConflict)
    assert conflict.skipped_stages == 2
    assert conflict.learned_cells == 2
    assert len(conflict.constraints) == 1
    assert verify.smt_solve_all(conflict.constraints).is_unsat
    assert solver.solve(verify.SmtFormula.truth(False)).conflicts == []


def test_nlsat_cell_limit_does_not_report_unsat():
    formula = verify.Eq("x**2", 2)
    limits = verify.NlsatLimits(max_variables=4, max_cells=0, max_steps=100)
    nlsat = verify.NlsatSolver(limits=limits).solve(formula)
    selected_nlsat = verify.SmtSolver(backend="nlsat", nlsat_limits=limits).solve(formula)

    assert verify.SmtSolver(backend="cad", nlsat_limits=limits).solve(formula).is_sat
    for result in (nlsat, selected_nlsat):
        assert result.is_unknown and not result.is_unsat
        assert result.reason is not None and "cell" in result.reason.lower()
        assert result.model is None and result.conflicts == []


def test_smt_solver_rejects_an_unknown_backend():
    with pytest.raises(ValueError, match="backend"):
        verify.SmtSolver(backend="other")  # ty: ignore[invalid-argument-type]


def test_sos_decomposition_returns_exact_positive_weights():
    polynomial = E("(2/3)*(x**2 + x*y - y**2)**2")
    options = verify.SosOptions(max_columns=32, max_iterations=80, max_denominator=65_536)

    certificate = verify.decompose_sos(polynomial, options=options)

    assert isinstance(certificate, verify.SosCertificate)
    assert certificate.basis_size > 0
    ((weight, square),) = certificate.weighted_squares
    assert isinstance(weight, Fraction) and weight == Fraction(2, 3)
    assert isinstance(square, Expr)
    assert certificate.verify(polynomial)
    assert not certificate.verify("x**4 + 2")


def test_sos_inconclusive_is_distinct_from_invalid_options():
    assert verify.decompose_sos("x**3") is None
    with pytest.raises(ValueError, match="SOS options"):
        verify.decompose_sos(0, options=verify.SosOptions(max_columns=0))


def test_putinar_certificate_replays_both_multiplier_types():
    polynomial = "1 - x**2 - y**2 + x*y"
    inequalities = ["1 - x**2 - y**2"]
    equalities = [E("y")]

    certificate = verify.putinar_certificate(polynomial, inequalities, equalities, max_degree=2)

    assert isinstance(certificate, verify.PutinarCertificate)
    assert certificate.degree_bound == 2
    assert isinstance(certificate.sigma0, verify.SosCertificate)
    (sigma,) = certificate.inequality_multipliers
    (multiplier,) = certificate.equality_multipliers
    assert sigma.weighted_squares
    assert isinstance(multiplier, Expr)
    assert certificate.verify(polynomial, inequalities, equalities)
    assert not certificate.verify(polynomial, inequalities, [])
    assert verify.putinar_certificate(polynomial, inequalities, equalities, max_degree=1) is None


def test_lyapunov_certificate_replays_ordered_nonlinear_dynamics():
    variables = [E("y"), "x"]
    dynamics = ["-y - x*y", "-x + y**2"]
    epsilon = Fraction(1, 2)

    certificate = verify.synthesize_lyapunov(variables, dynamics, degree_bound=2, epsilon=epsilon)

    assert isinstance(certificate, verify.LyapunovCertificate)
    assert isinstance(certificate.function, Expr)
    assert isinstance(certificate.value_sos, verify.SosCertificate)
    assert isinstance(certificate.decrease_sos, verify.SosCertificate)
    assert certificate.verify(variables, dynamics, epsilon)
    assert not certificate.verify(variables, ["y", "x"], epsilon)


@pytest.mark.parametrize("block_size", [None, 3])
def test_exact_svp_reports_coefficients_in_the_original_basis(block_size):
    rows = [[-5, 6, 1], [3, 7, 3], [-3, 2, -7]]
    basis = crypto.LatticeBasis(rows)

    certificate = basis.exact_svp(block_size=block_size, max_nodes=1000)

    assert isinstance(certificate, crypto.SvpCertificate)
    vector, coefficients = certificate.point
    assert vector == [sum(a * b for a, b in zip(coefficients, column)) for column in zip(*rows)]
    assert certificate.squared_norm == 59 == sum(coordinate**2 for coordinate in vector)
    assert certificate.verify(basis, max_nodes=1000)
    assert not certificate.verify(crypto.LatticeBasis([[1, 0, 0]]))


@pytest.mark.parametrize("method", ["enumeration", "kannan_embedding"])
def test_exact_cvp_preserves_fractional_squared_distance(method):
    basis = crypto.LatticeBasis([[4, 0], [0, 5]])
    target = [Fraction(17, 4), "16/3"]

    certificate = basis.exact_cvp(iter(target), method=method, max_nodes=100)

    assert isinstance(certificate, crypto.CvpCertificate)
    assert certificate.point == ([4, 5], [1, 1])
    assert isinstance(certificate.squared_distance, Fraction)
    assert certificate.squared_distance == Fraction(25, 144)
    assert certificate.verify(basis, target)
    assert not certificate.verify(basis, [4, 5])


def test_exact_cvp_limit_raises_and_success_counts_the_perpendicular_residual():
    basis = crypto.LatticeBasis([[2, 0]])
    target = [1, Fraction(7, 3)]

    with pytest.raises(RuntimeError, match="4-node budget"):
        basis.exact_cvp(target, method="kannan_embedding", max_nodes=4)
    certificate = basis.exact_cvp(target, method="kannan_embedding", max_nodes=5)

    assert certificate.squared_distance == Fraction(58, 9)
    assert certificate.verify(basis, target)
    with pytest.raises(ValueError, match="dimension"):
        basis.exact_cvp([1])
    with pytest.raises(ValueError, match="max_nodes must be positive"):
        basis.exact_svp(max_nodes=0)


def test_plonkish_cyclic_gates_copy_cells_and_fixed_lookup_tables():
    circuit = crypto.PlonkishCircuit(7, 2, 1, fixed_columns=[[2, 5]], instance_columns=1)
    a0, a_next, fixed = ("advice", 0, 0), ("advice", 0, 1), ("fixed", 0, 0)
    circuit.add_gate(None, [(1, [(a_next, 1)]), (6, [(fixed, 1)])])
    circuit.add_copy(("advice", 0, 0), ("instance", 0, 1))
    circuit.add_lookup([0], [[(1, [(a0, 1)])], [(1, [(fixed, 1)])]], [[5, 2], [6, 3]])

    assert circuit.is_satisfied([6, 5], [5, 2])
    assert not circuit.is_satisfied([6, 5], [5, 3])
    assert circuit.find_underconstrained_witnesses([6, 5]) == [[5, 2]]
    assert circuit.find_underconstrained_witnesses([6, 0]) == []
    with pytest.raises(ValueError, match="expected 2 public values"):
        circuit.is_satisfied([5], [5, 2])


def test_plonkish_lookup_verifies_ordered_tuple_membership_and_bounds_search():
    circuit = crypto.PlonkishCircuit(3, 1, 2)
    circuit.add_lookup(
        range(1), [[(1, [(("advice", column, 0), 1)])] for column in range(2)], [[1, 2], [2, 1]]
    )

    assert circuit.is_satisfied([], [1, 2])
    assert not circuit.is_satisfied([], [1, 1])
    witnesses = circuit.find_underconstrained_witnesses([])
    assert sorted(witnesses) == [[1, 2], [2, 1]]
    with pytest.raises(RuntimeError, match="work"):
        circuit.find_underconstrained_witnesses([], max_work=0)


def test_air_nonwrapping_transition_fiber_changes_with_boundary_conditions():
    circuit = crypto.AirCircuit(7, 3, 1, public_inputs=1)
    current, next_row, instance = ("advice", 0, 0), ("advice", 0, 1), ("instance", 0, 0)
    circuit.add_transition([(1, [(next_row, 1)]), (6, [(current, 1)]), (6, [])])
    public = [3]

    first, second = circuit.find_underconstrained_witnesses(public)
    assert first != second
    assert all(circuit.is_satisfied(public, trace) for trace in (first, second))
    assert not circuit.is_satisfied(public, [3, 5, 4])

    circuit.add_boundary(0, [(1, [(current, 1)]), (6, [(instance, 1)])])
    assert circuit.find_underconstrained_witnesses(public) == [[3, 4, 5]]
    circuit.add_boundary(2, [(1, [(current, 1)])])
    assert circuit.find_underconstrained_witnesses(public) == []


def test_air_rejects_rotated_boundary_queries():
    circuit = crypto.AirCircuit(7, 2, 1)

    with pytest.raises(ValueError, match="rotation 1"):
        circuit.add_boundary(0, [(1, [(("advice", 0, 1), 1)])])
