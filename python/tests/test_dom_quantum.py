from fractions import Fraction
from math import sqrt

import pytest
from symrs import Assumptions, E, I, pi
from symrs import quantum as q


@pytest.mark.parametrize(
    ("encode", "flip", "phase_flip"),
    [(q.jordan_wigner, "XI", "YI"), (q.bravyi_kitaev, "XX", "YX")],
)
def test_fermion_encodings_keep_the_phased_pauli_terms(encode, flip, phase_flip):
    create = q.SqExpr.create(q.Orbital.concrete(0))
    expansion = encode(create, qubits=2)

    assert isinstance(expansion, q.PauliExpansion)
    assert expansion.qubit_count == 2
    assert {
        (pauli.letters, pauli.phase): coefficient for pauli, coefficient in expansion.terms()
    } == {
        (flip, "1"): E("1/2"),
        (phase_flip, "-i"): E("1/2"),
    }
    with pytest.raises(ValueError, match="outside the"):
        encode(create, qubits=0)


def test_schrieffer_wolff_reports_coefficients_and_nonzero_gap():
    gap = E("Delta")
    result = q.schrieffer_wolff([gap, 0], [[0, 2], [2, 0]], [0, 1])

    assert isinstance(result, q.SchriefferWolff)
    assert result.domain_conditions == [(None, [gap])]
    s1, s2 = result.generators()
    h0, h1, h2, h3 = result.effective()
    zero = [[E(0), E(0)], [E(0), E(0)]]
    assert s1 == [[E(0), 2 / gap], [-2 / gap, E(0)]]
    assert h0 == [[gap, E(0)], [E(0), E(0)]]
    assert h2 == [[4 / gap, E(0)], [E(0), -4 / gap]]
    assert s2 == h1 == h3 == zero

    with pytest.raises(ValueError, match="zero energy gap"):
        q.schrieffer_wolff([1, 1], [[0, 1], [1, 0]], [0, 1])


def test_ccsd_projects_the_transformed_reference_singles_and_doubles():
    i, j = (q.Orbital.concrete(idx, "occupied") for idx in (0, 1))
    a, b = (q.Orbital.concrete(idx, "virtual") for idx in (2, 3))
    create, annihilate = q.SqExpr.create, q.SqExpr.annihilate
    h = q.SqExpr(5) + create(a) * annihilate(a) + create(b) * annihilate(b)
    t1 = create(a) * annihilate(i)
    t2 = create(a) * create(b) * annihilate(j) * annihilate(i)
    similarity = q.ccsd(h, t1 + t2.scale(3))

    assert isinstance(similarity, q.CcsdSimilarity)
    assert similarity.reference().scalar_value() == E(5)
    assert similarity.single(i, a).scalar_value() == E(1)
    assert similarity.double((i, j), (a, b)).scalar_value() == E(6)
    assert similarity.double((j, i), (a, b)).scalar_value() == E(-6)
    assert similarity.double((i, i), (a, b)).is_zero
    with pytest.raises(ValueError, match="occupied hole"):
        similarity.single(a, i)


def test_symbolic_lindbladian_uses_scoped_assumptions_and_row_major_order():
    omega = E("omega")
    facts = Assumptions()
    facts.nonnegative(omega)
    h = [[omega, 0], [0, 0]]

    with pytest.raises(ValueError, match="Hermiticity"):
        q.SymbolicLindbladian(h, [])

    generator = q.SymbolicLindbladian(h, [], assumptions=facts)
    derivative = generator.apply([[0, 1], [0, 0]])
    assert derivative == [[E(0), -I * omega], [E(0), E(0)]]
    assert [row[1] for row in generator.superoperator()] == [E(0), -I * omega, E(0), E(0)]
    with pytest.raises(ValueError, match="input operator"):
        generator.apply([[1]])


def test_symbolic_lindbladian_preserves_unknown_rate_guard_even_after_cancellation():
    h = [[0, 0], [0, 0]]
    jump = [[0, 1], [0, 0]]
    rate = E("gamma")
    excited = [[0, 0], [0, 1]]
    derivative = q.SymbolicLindbladian.with_rates(h, [(rate, jump)]).apply(excited)

    assert derivative[0][0].without_conditions() == rate
    assert derivative[1][1].without_conditions() == -rate
    (guard,) = derivative[0][0].conditions
    assert "gamma" in guard
    zero = q.SymbolicLindbladian.with_rates(h, [(rate, h)]).apply(excited)[0][0]
    assert zero.without_conditions() == E(0)
    assert zero.conditions == [guard]


def test_exact_lindbladian_exposes_complex_row_major_action_and_nonunique_state():
    generator = q.ExactLindbladian([[0, (0, -1)], [(0, 1), 0]], [])
    derivative = generator.apply([[0, 1], [0, 0]])

    z = (E(0), E(0))
    assert derivative == [[(E(-1), E(0)), z], [z, (E(1), E(0))]]
    assert [row[1] for row in generator.superoperator()] == [*derivative[0], *derivative[1]]
    assert generator.steady_state() == ("non_unique", 1)


def test_exact_lindbladian_weighted_jump_returns_a_unique_exact_steady_state():
    h = [[0, 0], [0, 0]]
    jump = [[0, 1], [0, 0]]
    generator = q.ExactLindbladian.with_rates(h, [(Fraction(3, 2), jump)])
    z = (E(0), E(0))
    ground = [[(E(1), E(0)), z], [z, z]]

    assert generator.steady_state() == ("unique", ground)
    assert generator.apply(ground) == [[z, z], [z, z]]
    assert generator.superoperator()[0][3] == (E("3/2"), E(0))
    with pytest.raises(ValueError, match="nonnegative real number"):
        q.ExactLindbladian.with_rates(h, [(-1, jump)])
    with pytest.raises(TypeError, match="unconditional exact rational"):
        q.ExactLindbladian.with_rates(h, [(E("x") / E("x"), jump)])


def test_zx_t_optimizer_is_atomic_and_preserves_the_global_phase():
    circuit = q.Circuit(1)
    circuit.rz(0, pi / 4)
    circuit.phase(0, -pi / 4)
    before = circuit.to_zx()
    diagram = circuit.to_zx()

    assert diagram.t_count() == 2
    with pytest.raises(ValueError, match="rewrite budget"):
        diagram.optimize_t_count(max_steps=0)
    assert diagram.t_count() == 2

    result = diagram.optimize_t_count()
    assert isinstance(result, q.ZxTCountOptimization)
    assert (result.t_before, result.t_after, diagram.t_count()) == (2, 0, 0)
    assert result.rewrite_steps > 0
    assert diagram.clifford_t_tensor_eq(before)
    with pytest.raises(ValueError, match="global scalar phases"):
        diagram.clifford_t_tensor_eq(q.Circuit(1).to_zx())

    phase_shift = q.Circuit(1)
    phase_shift.add_global_phase(pi / 4)
    assert not phase_shift.to_zx().clifford_t_tensor_eq(q.Circuit(1).to_zx())


def test_zx_t_count_rejects_non_clifford_t_spider_phase():
    circuit = q.Circuit(1)
    circuit.phase(0, pi / 8)
    with pytest.raises(ValueError, match="not an exact multiple"):
        circuit.to_zx().t_count()


def test_stabilizer_code_from_signed_generators_reports_logical_operators():
    generators = [q.PauliString(word) for word in ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ")]
    code = q.StabilizerCode.from_stabilizers(5, [*generators, generators[0]])

    assert code.qubit_count == 5
    assert code.logical_qubit_count == 1
    assert len(code.stabilizers) == 4
    assert code.distance() == 3
    ((x, z),) = code.logical_pairs
    assert not x.commutes_with(z)
    assert all(x.commutes_with(check) and z.commutes_with(check) for check in code.stabilizers)

    empty_logical_space = q.StabilizerCode.from_stabilizers(1, [q.PauliString("Z", "-1")])
    assert empty_logical_space.stabilizers == [q.PauliString("Z", "-1")]
    assert empty_logical_space.logical_pairs == []
    assert empty_logical_space.distance() is None


def test_stabilizer_code_from_css_checks_reports_pure_logical_pairs():
    checks = [[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]]
    code = q.StabilizerCode.from_css(7, checks, checks)
    ((x, z),) = code.logical_pairs

    assert code.logical_qubit_count == 1
    assert code.distance() == 3
    assert set(x.letters) <= {"I", "X"}
    assert set(z.letters) <= {"I", "Z"}
    with pytest.raises(ValueError, match="anticommutes"):
        q.StabilizerCode.from_css(1, [[1]], [[1]])


def test_sdp_problem_returns_primal_dual_witnesses():
    problem = q.SdpProblem(2, [0, 1, 1, 0], [([1, 0, 0, 1], 1)])
    solution = problem.solve()

    assert isinstance(solution, q.SdpSolution)
    assert solution.dimension == 2
    assert solution.iterations > 0
    assert solution.primal == pytest.approx([0.5, -0.5, -0.5, 0.5])
    assert solution.dual == pytest.approx([-1])
    assert solution.slack == pytest.approx([1, 1, 1, 1])
    assert solution.primal_objective == pytest.approx(-1)
    assert solution.dual_objective == pytest.approx(-1)
    assert max(solution.duality_gap, solution.primal_residual, solution.dual_residual) <= 1e-8
    with pytest.raises(ValueError, match="symmetric row-major matrix"):
        q.SdpProblem(2, [0, 1, 0, 0], [])
    with pytest.raises(ValueError, match="tolerance and update limit must be positive"):
        problem.solve(max_iterations=0)


def test_tilted_chsh_terms_and_npa_solve_match_the_quantum_maximum():
    matrix = q.NpaMatrix.for_chsh("1+AB")
    terms = q.tilted_chsh_terms(1.0)
    assert terms[-1] == ([("A", 0)], 1.0)

    solution = q.solve_npa_bound(matrix, terms, tolerance=1e-8, max_iterations=150)
    assert -solution.dual_objective == pytest.approx(sqrt(10), abs=1e-7)
    assert -solution.primal_objective == pytest.approx(sqrt(10), abs=1e-7)
    with pytest.raises(ValueError, match="absent from the matrix"):
        q.solve_npa_bound(matrix, [([("A", 3)], 1.0)])
    with pytest.raises(ValueError, match="party must be A or B"):
        q.solve_npa_bound(matrix, [([("C", 0)], 1.0)])  # ty: ignore[invalid-argument-type]


def test_npa_bound_with_constraints_conditions_the_chsh_correlator():
    matrix = q.NpaMatrix.for_chsh("1")
    chsh = q.tilted_chsh_terms(0.0)[:-1]
    # The moment converter commutes Alice and Bob even when B is supplied first.
    solution = q.solve_npa_bound_with_constraints(
        matrix, chsh, [([([("B", 0), ("A", 0)], 1.0)], 0.0)]
    )

    assert -solution.dual_objective == pytest.approx(1.5 * sqrt(3), abs=1e-7)
    assert solution.primal[3] == pytest.approx(0, abs=1e-8)
    assert len(solution.dual) == len(q.solve_npa_bound(matrix, chsh).dual) + 1


def test_i3322_terms_include_the_normalization_and_work_in_a_three_setting_sdp():
    terms = q.i3322_terms()
    assert terms[0] == ([], -1.0)
    assert sum(weight for _, weight in terms) == 0
    matrix = q.NpaMatrix("1+AB", alice_settings=3, bob_settings=3)

    solution = q.solve_npa_bound(matrix, terms)
    assert -solution.dual_objective == pytest.approx(0.2514709, abs=1e-7)
