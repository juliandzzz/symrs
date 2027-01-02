"""Exact identities and extension contracts for the native TCS domains."""

from __future__ import annotations

from fractions import Fraction
from importlib import import_module
from typing import cast

import pytest
from symrs import E, Expr, polynomial, simplify, tcs
from symrs.tcs import proof_complexity


def test_tcs_namespaces_are_importable() -> None:
    for name in (
        "boolean",
        "algebraic_complexity",
        "proof_complexity",
        "algorithms",
        "spectral_graph",
    ):
        assert import_module(f"symrs.tcs.{name}") is getattr(tcs, name)


def test_tcs_limits_match_native_defaults() -> None:
    limits = tcs.TcsLimits(max_states=12)
    defaults = tcs.TcsLimits()
    assert (limits.max_states, limits.max_matrix_entries, limits.max_work) == (
        12,
        defaults.max_matrix_entries,
        defaults.max_work,
    )


def test_boolean_walsh_parity_and_noise() -> None:
    b = tcs.boolean
    parity = b.BooleanFunction.parity(3)
    signs = parity.sign_values()
    spectrum = parity.fourier()
    assert spectrum.coefficients == [0] * 7 + [1]
    assert type(spectrum.coefficients[0]) is Fraction
    assert spectrum.inverse().values == signs.values
    assert spectrum.verify_parseval(signs)
    assert spectrum.parseval_sum() == signs.mean_square() == signs.variance() == 1
    assert (spectrum.sparsity(), spectrum.degree(), spectrum.l1_norm()) == (1, 3, 1)
    assert spectrum.influence(0) == 1
    assert spectrum.total_influence() == 3

    rho = Fraction(2, 3)
    assert spectrum.noise_stability(rho) == rho**3
    assert spectrum.noise_operator(rho).values == [rho**3 * sign for sign in signs.values]
    assert spectrum.stability_coefficients() == [0, 0, 0, 1]
    r = E("r")
    assert simplify(spectrum.noise_stability_expr(r) - r**3).is_zero()


def test_boolean_rational_transform_round_trips_large_exact_inputs() -> None:
    b = tcs.boolean
    large = Fraction(2**100 + 1, 3)
    table = b.RationalCubeFunction([large, "1/5"])
    spectrum = table.fourier()
    assert spectrum.coefficients == [(large + Fraction(1, 5)) / 2, (large - Fraction(1, 5)) / 2]
    assert spectrum.inverse().values == [large, Fraction(1, 5)]
    assert spectrum.verify_parseval(table)
    assert not spectrum.verify_parseval(b.RationalCubeFunction([0]))


def test_boolean_disjunction_query_measures() -> None:
    disjunction = tcs.boolean.BooleanFunction.disjunction(3)
    assert (disjunction.sensitivity().zero, disjunction.sensitivity().one) == (3, 1)
    assert disjunction.sensitivity().overall == disjunction.block_sensitivity() == 3
    assert disjunction.block_sensitivity_at(3) == 1
    local = disjunction.certificate_at(3)
    assert local.input == 3 and local.size == 1
    assert disjunction.verify_certificate(local.input, local.fixed_mask)
    assert not disjunction.verify_certificate(local.input, 0)
    worst = disjunction.certificate_complexity()
    assert (worst.input, worst.fixed_mask, worst.size) == (0, 7, 3)


def test_boolean_symmetric_degree_primal_and_dual() -> None:
    b = tcs.boolean
    f = b.SymmetricFunction.from_truth_table(b.BooleanFunction.disjunction(2))
    assert f.weight_values == [False, True, True]
    epsilon = Fraction(1, 5)
    bound = f.approximate_degree(epsilon)
    assert bound.degree == 2
    assert f.verify_approximant(bound.polynomial, epsilon)
    assert [bound.polynomial.evaluate(w) for w in range(3)] == [0, 1, 1]
    assert bound.lower_degree_witness is not None
    assert f.verify_dual_polynomial(1, epsilon, bound.lower_degree_witness)
    assert not f.verify_dual_polynomial(1, epsilon, [0, 0, 0])
    assert f.approximate_degree(Fraction(1, 4)).degree == 1
    assert f.approximate_degree(Fraction(1, 2)).lower_degree_witness is None


def test_boolean_walsh_minimax_primal_and_dual() -> None:
    b = tcs.boolean
    f = b.RationalCubeFunction([0, 1, 1, 0])
    bound = b.minimax_walsh_approximation(f, 1)
    assert bound.error == Fraction(1, 2)
    assert bound.coefficients == [Fraction(1, 2), 0, 0]
    assert bound.verify(f, 1)
    assert not bound.verify(f, 2)
    forged = b.WalshApproximation(bound.coefficients, [0, 0, 0, 0], bound.error)
    assert not forged.verify(f, 1)
    assert f.verify_dual_polynomial(1, Fraction(1, 3), bound.dual_mass)
    assert not f.verify_dual_polynomial(1, bound.error, bound.dual_mass)
    assert b.BooleanFunction.parity(2).verify_dual_polynomial(
        1, Fraction(3, 4), [-mass for mass in bound.dual_mass]
    )


def test_boolean_symmetrization() -> None:
    b = tcs.boolean
    table = b.RationalCubeFunction([0, 3, 7, 10])
    assert b.symmetrize(table).binomial_coefficients == [0, 5]
    p = polynomial("x^2*y + x + 3")
    assert b.symmetrize_polynomial(p, 4).binomial_coefficients == [
        3,
        Fraction(1, 4),
        Fraction(1, 6),
    ]


def test_boolean_invalid_inputs_and_limits() -> None:
    b = tcs.boolean
    with pytest.raises(ValueError, match="power of two"):
        b.BooleanFunction([True, False, True])
    with pytest.raises(ValueError, match="work limit exceeded: states"):
        b.BooleanFunction.disjunction(3, limits=tcs.TcsLimits(max_states=4))
    with pytest.raises(ValueError, match="outside the cube"):
        b.BooleanFunction.parity(2).certificate_at(4)
    spectrum = b.BooleanFunction.conjunction(2).fourier()
    with pytest.raises(TypeError, match="exact rational constant"):
        spectrum.noise_stability(E("x"))
    with pytest.raises(ValueError, match="correlation"):
        spectrum.noise_stability(Fraction(3, 2))


_ac = tcs.algebraic_complexity


def test_algebraic_complexity_partial_derivative_matrices() -> None:
    f = Expr("x^2*y")
    matrix = _ac.partial_derivative_matrix(f, 1)

    assert matrix.variables == ["x", "y"]
    assert matrix.derivatives == [[0, 1], [1, 0]]
    assert matrix.monomials == [[0, 2], [1, 1], [2, 0]]
    assert matrix.shape == (2, 3)
    assert matrix.coefficients == [
        [Fraction(0), Fraction(0), Fraction(1)],
        [Fraction(0), Fraction(2), Fraction(0)],
    ]
    assert all(isinstance(value, Fraction) for row in matrix.coefficients for value in row)
    assert matrix.rank() == 2

    second = _ac.partial_derivative_matrix(f, 2)
    assert second.shape == (3, 2)
    assert second.coefficients == [
        [Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(2)],
        [Fraction(2), Fraction(0)],
    ]

    shifted = _ac.shifted_partial_derivative_matrix(f, 1, 1)
    assert shifted.shifts == [[0, 0], [0, 1], [1, 0]]
    assert shifted.shape == (6, 7)
    expected = [[Fraction(0)] * 7 for _ in range(6)]
    for row, column, value in [
        (0, 4, 1),
        (1, 5, 1),
        (2, 6, 1),
        (3, 2, 2),
        (4, 3, 2),
        (5, 5, 2),
    ]:
        expected[row][column] = Fraction(value)
    assert shifted.coefficients == expected
    assert shifted.rank() == 5


def test_algebraic_complexity_jacobian_certificates() -> None:
    x = Expr("x")
    y = Expr("y")
    f = Expr("x^2*y")
    g = Expr("x*y^2")
    h = Expr("x^3*y^3")
    polynomials = [h, f, g]

    certificate = _ac.symbolic_jacobian_rank(polynomials)
    assert certificate.rank == 2
    assert certificate.verify(polynomials)

    alternate = _ac.JacobianRankCertificate([1, 2], [x, y])
    assert alternate.polynomial_indices == [1, 2]
    assert alternate.variables == ["x", "y"]
    assert alternate.rank == 2
    assert alternate.verify(polynomials)

    for invalid in [
        _ac.JacobianRankCertificate([0, 0], [x, y]),
        _ac.JacobianRankCertificate([0, 1], [x, x]),
        _ac.JacobianRankCertificate([0], [x]),
    ]:
        assert not invalid.verify(polynomials)

    constant = _ac.symbolic_jacobian_rank([Expr("1")])
    assert constant.rank == 0
    assert constant.verify([Expr("1")])


def test_algebraic_complexity_waring_rank() -> None:
    certificate = _ac.binary_waring_rank([1, 0, -3, 0])
    assert certificate.rank == 2
    assert certificate.apolar_form == [Fraction(1), Fraction(0), Fraction(1)]
    assert certificate.verify([1, 0, -3, 0])

    cubic = _ac.binary_waring_rank([1, 0, 0, 1])
    assert cubic.rank == 2
    assert cubic.apolar_form == [Fraction(0), Fraction(1), Fraction(0)]
    assert cubic.verify([1, 0, 0, 1])

    zero = _ac.binary_waring_rank([0, 0, 0])
    assert zero.rank == 0
    assert zero.apolar_form == [Fraction(1)]
    assert zero.verify([0, 0, 0])

    assert _ac.binary_waring_rank([3]).rank == 1
    assert _ac.binary_waring_rank([0, 0, 1, 0, 0]).rank == 3
    assert _ac.binary_waring_rank([0, 0, 0, 1, 0]).rank == 4

    assert not _ac.BinaryWaringCertificate([1, 0, 1]).verify([1, 0, 0, 1])
    assert not _ac.BinaryWaringCertificate([0, 0, 0, 1]).verify([0, 1, 0, 0])
    assert not _ac.BinaryWaringCertificate([1, 0]).verify([1, 0, 0, 1])


def test_algebraic_complexity_catalecticant() -> None:
    matrix = _ac.binary_catalecticant([1, 2, 3, 4], 2)
    assert matrix == [
        [Fraction(1), Fraction(2, 3), Fraction(1)],
        [Fraction(2, 3), Fraction(1), Fraction(4)],
    ]


def test_algebraic_complexity_strassen_identities() -> None:
    terms = _ac.strassen_2x2()
    assert len(terms) == 7
    assert terms[0].left == [Fraction(1), Fraction(0), Fraction(0), Fraction(1)]
    assert terms[0].right == [Fraction(1), Fraction(0), Fraction(0), Fraction(1)]
    assert terms[0].output == [Fraction(1), Fraction(0), Fraction(0), Fraction(1)]
    assert terms[1].output == [Fraction(0), Fraction(0), Fraction(1), Fraction(-1)]
    assert _ac.verify_brent(_ac.MatrixMultiplicationShape(2, 2, 2), terms) == []

    shape = _ac.MatrixMultiplicationShape(4, 4, 4)
    terms = _ac.strassen_4x4()
    assert len(terms) == 49
    assert _ac.verify_brent(shape, terms) == []

    residuals = _ac.verify_brent(shape, terms[1:])
    expected = {((a, a), (b, b), (c, c)) for a in range(4) for b in range(4) for c in range(4)}
    assert len(residuals) == len(expected) == 64
    assert {(item.left, item.right, item.output) for item in residuals} == expected
    assert all(item.difference == Fraction(-1) for item in residuals)


def test_algebraic_complexity_rectangular_brent() -> None:
    shape = _ac.MatrixMultiplicationShape(2, 3, 2)
    terms = [
        _ac.FactorTriple(
            _ac_basis(6, i * 3 + j),
            _ac_basis(6, j * 2 + k),
            _ac_basis(4, i * 2 + k),
        )
        for i in range(2)
        for j in range(3)
        for k in range(2)
    ]
    assert _ac.verify_brent(shape, terms) == []


def test_algebraic_complexity_errors_and_limits() -> None:
    with pytest.raises(ValueError):
        _ac.binary_waring_rank([])
    with pytest.raises(ValueError):
        _ac.verify_brent(_ac.MatrixMultiplicationShape(0, 0, 0), [])
    with pytest.raises(ValueError):
        _ac.partial_derivative_matrix("1/x", 1)
    with pytest.raises(ValueError):
        _ac.verify_brent(
            _ac.MatrixMultiplicationShape(1, 1, 1),
            [_ac.FactorTriple([1], [], [1])],
        )
    with pytest.raises(ValueError):
        _ac.shifted_partial_derivative_matrix(
            "x*y", 1, 1, limits=tcs.TcsLimits(max_matrix_entries=3)
        )
    with pytest.raises(TypeError):
        _ac.binary_waring_rank("1/2")
    with pytest.raises(TypeError):
        _ac.binary_waring_rank([Expr("x")])
    with pytest.raises(TypeError):
        _ac.JacobianRankCertificate([0], [Expr("x+y")])

    matrix = _ac.partial_derivative_matrix("x^2", 1, limits=tcs.TcsLimits())
    assert matrix.rank(limits=tcs.TcsLimits()) == 1


def _ac_basis(size: int, index: int) -> list[int]:
    values = [0] * size
    values[index] = 1
    return values


_spectral = tcs.spectral_graph


def _spectral_looped_prism(ring_size: int):
    edges = []
    for u in range(ring_size):
        v = (u + 1) % ring_size
        edges.extend(
            [
                (u, v, 1),
                (u + ring_size, v + ring_size, 1),
                (u, u + ring_size, 1),
                (u, u, 1),
                (u + ring_size, u + ring_size, 1),
            ]
        )
    return _spectral.WeightedGraph(2 * ring_size, edges)


def test_spectral_graph_matrix_tree_data() -> None:
    graph = _spectral.WeightedGraph(
        3,
        [
            (0, 1, Fraction(1, 2)),
            (1, 0, Fraction(3, 2)),
            (1, 2, Fraction(3, 4)),
            (0, 2, 4),
            (1, 1, Fraction(2, 3)),
        ],
    )
    assert graph.order == 3
    assert graph.edges == [
        (0, 1, Fraction(1, 2)),
        (1, 0, Fraction(3, 2)),
        (1, 2, Fraction(3, 4)),
        (0, 2, Fraction(4)),
        (1, 1, Fraction(2, 3)),
    ]
    assert graph.adjacency() == [
        [Fraction(0), Fraction(2), Fraction(4)],
        [Fraction(2), Fraction(4, 3), Fraction(3, 4)],
        [Fraction(4), Fraction(3, 4), Fraction(0)],
    ]
    assert graph.degrees() == [Fraction(6), Fraction(49, 12), Fraction(19, 4)]
    assert graph.degree_matrix() == [
        [Fraction(6), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(49, 12), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(19, 4)],
    ]
    assert graph.laplacian() == [
        [Fraction(6), Fraction(-2), Fraction(-4)],
        [Fraction(-2), Fraction(11, 4), Fraction(-3, 4)],
        [Fraction(-4), Fraction(-3, 4), Fraction(19, 4)],
    ]
    assert graph.spanning_tree_weight() == Fraction(25, 2)
    assert _spectral.WeightedGraph.from_edges([(0, 2, 1)]).order == 3
    assert _spectral.WeightedGraph.from_edges([(0, 1, Fraction(-2, -4))]).edges == [
        (0, 1, Fraction(1, 2))
    ]


def test_spectral_graph_electrical_certificates() -> None:
    graph = _spectral.WeightedGraph(
        5,
        [
            (0, 1, Fraction(1, 2)),
            (0, 1, Fraction(3, 2)),
            (1, 2, Fraction(1, 3)),
            (1, 1, Fraction(7, 3)),
            (3, 4, 50),
            (2, 3, 0),
        ],
    )
    certificate = graph.resistance_certificate(0, 2)
    assert certificate.resistance == Fraction(7, 2)
    assert certificate.potentials == [
        Fraction(7, 2),
        Fraction(3),
        Fraction(0),
        Fraction(0),
        Fraction(0),
    ]
    assert graph.verify_resistance_certificate(0, 2, certificate)
    assert graph.effective_resistance(2, 0) == Fraction(7, 2)
    assert graph.commute_time(0, 2) == Fraction(98, 3)
    shifted = _spectral.ResistanceCertificate(
        certificate.resistance, [potential + 11 for potential in certificate.potentials]
    )
    assert graph.verify_resistance_certificate(0, 2, shifted)
    corrupted = _spectral.ResistanceCertificate(
        certificate.resistance,
        [
            certificate.potentials[0],
            certificate.potentials[1] + 1,
            *certificate.potentials[2:],
        ],
    )
    assert not graph.verify_resistance_certificate(0, 2, corrupted)
    assert not graph.verify_resistance_certificate(
        0, 2, _spectral.ResistanceCertificate(2, certificate.potentials)
    )
    assert graph.commute_time(3, 3) == 0
    with pytest.raises(ValueError, match="disconnected components"):
        graph.commute_time(0, 3)
    with pytest.raises(ValueError, match="terminal vertex out of range"):
        graph.effective_resistance(0, 5)


def test_spectral_graph_ihara_arcs_and_zeta() -> None:
    graph = _spectral.WeightedGraph.from_edges([(0, 0, 1), (0, 1, 1), (1, 0, 1)])
    assert graph.hashimoto_matrix() == [
        [1, 0, 1, 0, 0, 1],
        [0, 1, 1, 0, 0, 1],
        [0, 0, 0, 0, 1, 0],
        [1, 1, 0, 0, 0, 1],
        [1, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
    ]
    zeta = graph.ihara_zeta_inverse()
    assert zeta.variables == ["u"]
    assert zeta.to_expr() == E("1 - 2*u - u^2 + 3*u^4 + 2*u^5 - 3*u^6")
    assert _spectral.WeightedGraph(0, []).ihara_zeta_inverse().to_expr() == E("1")
    with pytest.raises(ValueError, match="unit edge weights"):
        _spectral.WeightedGraph.from_edges([(0, 1, 2)]).hashimoto_matrix()


def test_spectral_graph_ramanujan_certificates() -> None:
    k4 = _spectral.WeightedGraph.from_edges(
        [(0, 1, 1), (0, 2, 1), (0, 3, 1), (1, 2, 1), (1, 3, 1), (2, 3, 1)]
    )
    certificate = k4.ramanujan_certificate()
    assert certificate.is_ramanujan
    assert certificate.nontrivial_characteristic.variables == ["x"]
    assert certificate.nontrivial_coefficients == [343, 147, 21, 1]
    assert k4.verify_ramanujan_certificate(certificate)
    assert k4.verify_ramanujan_certificate(
        _spectral.RamanujanCertificate(certificate.nontrivial_characteristic, True)
    )
    assert not k4.verify_ramanujan_certificate(
        _spectral.RamanujanCertificate.from_coefficients([344, 147, 21, 1], True)
    )
    assert not k4.verify_ramanujan_certificate(
        _spectral.RamanujanCertificate.from_coefficients([343, 147, 21, 1], False)
    )

    endpoint = _spectral_looped_prism(6)
    assert endpoint.is_ramanujan()
    counterexample = _spectral_looped_prism(7)
    assert not counterexample.is_ramanujan()
    assert counterexample.verify_ramanujan_certificate(counterexample.ramanujan_certificate())

    disconnected = _spectral.WeightedGraph.from_edges([(0, 1, 1), (2, 3, 1)])
    with pytest.raises(ValueError, match="connected graph"):
        disconnected.is_ramanujan()
    with pytest.raises(ValueError, match="univariate in x"):
        _spectral.RamanujanCertificate("y^2 + 1", True)


def test_spectral_graph_tutte_chromatic_flow_and_matching() -> None:
    triangle = _spectral.WeightedGraph.from_edges([(0, 1, 1), (1, 2, 1), (2, 0, 1)])
    tutte = triangle.tutte_polynomial()
    assert tutte.variables == ["x", "y"]
    assert tutte.to_expr() == E("x^2 + x + y")
    assert triangle.chromatic_polynomial().to_expr() == E("q^3 - 3*q^2 + 2*q")
    assert triangle.flow_polynomial().to_expr() == E("q - 1")
    assert triangle.all_terminal_reliability_polynomial().to_expr() == E("3*p^2 - 2*p^3")
    assert triangle.matching_polynomial().to_expr() == E("x^3 - 3*x")

    multigraph = _spectral.WeightedGraph(
        6,
        [
            (0, 1, 0),
            (1, 0, -1),
            (1, 2, Fraction(2, 5)),
            (4, 5, 3),
            (2, 2, 0),
        ],
    )
    assert multigraph.tutte_polynomial().to_expr() == E("x^3*y + x^2*y^2")
    assert multigraph.chromatic_polynomial().term_count == 0
    assert multigraph.flow_polynomial().term_count == 0
    assert multigraph.all_terminal_reliability_polynomial().term_count == 0
    assert multigraph.matching_polynomial().to_expr() == E("x^6 - 4*x^4 + 3*x^2")


def test_spectral_graph_rejects_invalid_inputs_and_limits() -> None:
    with pytest.raises(ValueError, match="edge endpoint out of range"):
        _spectral.WeightedGraph(2, [(0, 2, 1)])
    with pytest.raises(TypeError, match="exact rational constant"):
        _spectral.WeightedGraph(2, [(0, 1, E("x"))])
    negative = _spectral.WeightedGraph.from_edges([(0, 1, -1)])
    with pytest.raises(ValueError, match="nonnegative conductances"):
        negative.effective_resistance(0, 1)

    triangle = _spectral.WeightedGraph.from_edges([(0, 1, 1), (1, 2, 1), (2, 0, 1)])
    with pytest.raises(ValueError, match="work limit exceeded: states"):
        triangle.tutte_polynomial(limits=tcs.TcsLimits(max_states=1))
    with pytest.raises(ValueError, match="work limit exceeded: operations"):
        triangle.adjacency(limits=tcs.TcsLimits(max_work=0))
    with pytest.raises(ValueError, match="nonnegative conductances"):
        negative.resistance_certificate(0, 1)
    with pytest.raises(TypeError, match="non-text iterable"):
        _spectral.RamanujanCertificate.from_coefficients("x", True)


def test_proof_complexity_polynomial_calculus_rules() -> None:
    pc = tcs.proof_complexity
    variables = ["x"]
    inputs = [polynomial("x - 2", variables)]
    proof = [
        pc.PcLine(polynomial("x - 2", variables), pc.PcRule.input(0)),
        pc.PcLine(polynomial("x^2 - x", variables), pc.PcRule.boolean("x")),
        pc.PcLine(polynomial("x^2 - 2*x", variables), pc.PcRule.multiply(0, "x")),
        pc.PcLine(
            polynomial("x", variables),
            pc.PcRule.linear_combination(1, Fraction(1), 2, Fraction(-1)),
        ),
        pc.PcLine(
            polynomial("2"),
            pc.PcRule.linear_combination(3, Fraction(1), 0, Fraction(-1)),
        ),
        pc.PcLine(
            polynomial("1"),
            pc.PcRule.linear_combination(4, Fraction(1, 2), 4, Fraction(0)),
        ),
    ]
    boolean = pc.PcMode.boolean()
    assert boolean.kind == "boolean" and boolean.pairs == []
    assert proof[0].rule.kind == "input"
    assert simplify(proof[2].polynomial.to_expr() - E("x^2 - 2*x")).is_zero()

    assert pc.verify_polynomial_calculus(variables, inputs, boolean, proof, 2)
    assert not pc.verify_polynomial_calculus(variables, inputs, boolean, proof, 1)
    with pytest.raises(ValueError, match="Boolean axiom is not enabled"):
        pc.verify_polynomial_calculus(variables, inputs, pc.PcMode.rational(), proof, 2)

    proof[2] = pc.PcLine(polynomial("x^2 - 3*x", variables), pc.PcRule.multiply(0, "x"))
    assert not pc.verify_polynomial_calculus(variables, inputs, boolean, proof, 2)
    proof[2] = pc.PcLine(polynomial("x^2 - 2*x", variables), pc.PcRule.multiply(2, "x"))
    with pytest.raises(ValueError, match="earlier line"):
        pc.verify_polynomial_calculus(variables, inputs, boolean, proof, 2)


def test_proof_complexity_pcr_requires_disjoint_complements() -> None:
    pc = tcs.proof_complexity
    variables = ["x", "y"]
    x = polynomial("x", ["x"])
    y = polynomial("y", ["y"])
    proof = [
        pc.PcLine(x, pc.PcRule.input(0)),
        pc.PcLine(y, pc.PcRule.input(1)),
        pc.PcLine(
            polynomial("x + y", variables),
            pc.PcRule.linear_combination(0, Fraction(1), 1, Fraction(1)),
        ),
        pc.PcLine(
            polynomial("x + y - 1", variables),
            pc.PcRule.complement("y"),
        ),
        pc.PcLine(
            polynomial("1"),
            pc.PcRule.linear_combination(2, Fraction(1), 3, Fraction(-1)),
        ),
    ]
    mode = pc.PcMode.resolution([("x", "y")])
    assert mode.kind == "resolution" and mode.pairs == [("x", "y")]
    assert pc.verify_polynomial_calculus(variables, [x, y], mode, proof, 1)
    with pytest.raises(ValueError, match="declared PCR pair"):
        pc.verify_polynomial_calculus(variables, [x, y], pc.PcMode.boolean(), proof, 1)
    with pytest.raises(ValueError, match="disjoint declared variables"):
        pc.verify_polynomial_calculus(
            variables,
            [x, y],
            pc.PcMode.resolution([("x", "y"), ("x", "y")]),
            proof,
            1,
        )


def test_proof_complexity_boolean_multilinear_reduce() -> None:
    pc = tcs.proof_complexity
    variables = ["x", "y"]
    source = polynomial("3*x^3*y^2 - 2*x*y + y^4 - y^2 + 7", variables)
    reduced = pc.boolean_multilinear_reduce(source)
    assert reduced.variables == variables
    assert simplify(reduced.to_expr() - E("x*y + 7")).is_zero()
    with pytest.raises(ValueError, match="work limit exceeded: operations"):
        pc.boolean_multilinear_reduce(source, limits=tcs.TcsLimits(max_work=1))
    with pytest.raises(TypeError):
        pc.boolean_multilinear_reduce(cast(Expr, object()))


def test_proof_complexity_nullstellensatz_certificates() -> None:
    pc = tcs.proof_complexity
    variables = ["x"]
    axioms = [polynomial("x^2 - 2", variables), polynomial("x - 1", variables)]
    certificate = pc.search_nullstellensatz(variables, axioms, 2)
    assert certificate is not None
    first, second = certificate.cofactors
    assert simplify(first.to_expr() + 1).is_zero()
    assert simplify(second.to_expr() - E("x + 1")).is_zero()
    assert certificate.verify(variables, axioms, 2)
    assert not certificate.verify(variables, axioms, 1)
    assert pc.search_nullstellensatz(variables, axioms, 1) is None

    bogus = pc.NullstellensatzCertificate([polynomial("1"), second])
    assert not bogus.verify(variables, axioms, 2)
    with pytest.raises(ValueError, match="one cofactor is required per equality"):
        pc.NullstellensatzCertificate([]).verify(variables, axioms, 2)

    ring = ["x", "y"]
    embedded = pc.search_nullstellensatz(
        ring,
        [polynomial("x*y - 1", ring), polynomial("0", ring), polynomial("x", ring)],
        2,
    )
    assert embedded is not None
    embedded_cofactors = embedded.cofactors
    assert simplify(embedded_cofactors[0].to_expr() + 1).is_zero()
    assert embedded_cofactors[1].term_count == 0
    assert simplify(embedded_cofactors[2].to_expr() - E("y")).is_zero()

    constant = pc.search_nullstellensatz([], [polynomial("3/7")], 0)
    assert constant is not None
    assert simplify(constant.cofactors[0].to_expr() - E("7/3")).is_zero()
    with pytest.raises(ValueError, match="matrix entries"):
        pc.search_nullstellensatz(
            ["x", "y"],
            [polynomial("x", ["x", "y"])],
            2,
            limits=tcs.TcsLimits(max_matrix_entries=2),
        )


def test_proof_complexity_ldl_certificates() -> None:
    pc = tcs.proof_complexity
    matrix = [[1, 2, 1], [2, 4, 2], [1, 2, 3]]
    certificate = pc.certify_psd(matrix)
    assert certificate is not None
    independent = pc.LdlCertificate.from_factors([[], [2], [1, 0]], [1, 0, 2])
    assert certificate.factors() == independent.factors()
    assert certificate.factors() == (
        [[], [Fraction(2)], [Fraction(1), Fraction(0)]],
        [Fraction(1), Fraction(0), Fraction(2)],
    )
    assert independent.verify(matrix)
    forged = pc.LdlCertificate.from_factors([[], [2], [1, 0]], [1, 0, 3])
    assert not forged.verify(matrix)
    assert pc.certify_psd([[0, 1], [1, 0]]) is None
    with pytest.raises(ValueError, match="must be square"):
        pc.certify_psd([[1, 2]])
    with pytest.raises(ValueError, match="matrix entries"):
        pc.certify_psd(matrix, limits=tcs.TcsLimits(max_matrix_entries=8))


def test_proof_complexity_moments_rational_point() -> None:
    pc = tcs.proof_complexity
    candidate = pc.Pseudoexpectation(
        ["x"],
        3,
        {
            (0,): 1,
            (1,): Fraction(1, 2),
            (2,): Fraction(1, 4),
            (3,): Fraction(1, 8),
        },
    )
    assert candidate.variables == ["x"]
    assert candidate.degree_bound == 3
    assert candidate.expectation(polynomial("3*x^2 + x", ["x"])) == Fraction(5, 4)

    variables = ["x"]
    constraints = pc.SosConstraints(
        equalities=[polynomial("2*x - 1", variables)],
        inequalities=[polynomial("x", variables), polynomial("x^4 - 1", variables)],
    )
    computed = candidate.certify(constraints)
    assert computed is not None
    moment, localizing = computed.factors()
    assert moment.factors() == (
        [[], [Fraction(1, 2)]],
        [Fraction(1), Fraction(0)],
    )
    assert localizing[0] is not None
    assert localizing[0].factors() == (
        [[], [Fraction(1, 2)]],
        [Fraction(1, 2), Fraction(0)],
    )
    assert localizing[1] is None
    assert computed.verify(candidate, constraints)
    forged = pc.PseudoexpectationCertificate.from_factors(moment, [moment, None])
    assert not forged.verify(candidate, constraints)


def test_proof_complexity_moment_matrix_labels() -> None:
    pc = tcs.proof_complexity
    candidate = pc.Pseudoexpectation(
        ["x", "y"],
        2,
        {
            (0, 0): 1,
            (0, 1): 3,
            (1, 0): 2,
            (0, 2): 9,
            (1, 1): 6,
            (2, 0): 4,
        },
    )
    matrix = candidate.moment_matrix()
    assert matrix.basis == [[0, 0], [0, 1], [1, 0]]
    assert matrix.entries == [
        [Fraction(1), Fraction(3), Fraction(2)],
        [Fraction(3), Fraction(9), Fraction(6)],
        [Fraction(2), Fraction(6), Fraction(4)],
    ]
    as_matrix = matrix.to_matrix()
    assert as_matrix.shape == (3, 3)
    assert as_matrix[0, 1] == 3
    assert as_matrix[2, 2] == 4
    with pytest.raises(ValueError, match="one exponent per variable"):
        pc.Pseudoexpectation(["x"], 2, {(0, 0): 1})
    with pytest.raises(ValueError, match="outside the truncated ring"):
        pc.Pseudoexpectation(["x"], 2, {(3,): 1})
    assert pc.Pseudoexpectation(["x"], 3, {}).certify(pc.SosConstraints()) is None
    with pytest.raises(ValueError, match="matrix entries"):
        pc.Pseudoexpectation(["x"], 3, {(0,): 1}).certify(
            pc.SosConstraints(), limits=tcs.TcsLimits(max_matrix_entries=3)
        )


def test_proof_complexity_boolean_moments() -> None:
    pc = tcs.proof_complexity
    candidate = pc.Pseudoexpectation.boolean(["x"], 4, {(0,): 1, (1,): Fraction(1, 2)})
    x = polynomial("x", ["x"])
    assert candidate.expectation(polynomial("x^2", ["x"])) == Fraction(1, 2)
    assert candidate.expectation(x) == Fraction(1, 2)
    matrix = candidate.moment_matrix()
    assert matrix.basis == [[0], [1]]
    assert matrix.entries == [
        [Fraction(1), Fraction(1, 2)],
        [Fraction(1, 2), Fraction(1, 2)],
    ]
    constraints = pc.SosConstraints(
        equalities=[polynomial("x^2 - x", ["x"])],
        inequalities=[polynomial("x^3", ["x"])],
    )
    computed = candidate.certify(constraints)
    assert computed is not None
    _, localizing = computed.factors()
    assert localizing[0] is not None
    assert localizing[0].factors() == (
        [[], [Fraction(1)]],
        [Fraction(1, 2), Fraction(0)],
    )
    assert computed.verify(candidate, constraints)
    with pytest.raises(ValueError, match="squarefree"):
        pc.Pseudoexpectation.boolean(["x"], 4, {(2,): 1})


def test_proof_complexity_positivstellensatz_refutation() -> None:
    pc = tcs.proof_complexity
    constraints = pc.SosConstraints(
        equalities=[polynomial("x - y", ["x", "y"])],
        inequalities=[polynomial("x", ["x"]), polynomial("-y - 1", ["y"])],
    )
    certificate = pc.PositivstellensatzCertificate(
        equality_cofactors=[polynomial("-1")],
        terms=[
            pc.SosPreorderTerm([0], [pc.WeightedSquare(1, polynomial("1"))]),
            pc.SosPreorderTerm([1], [pc.WeightedSquare(1, polynomial("1"))]),
        ],
    )
    assert certificate.verify(-1, constraints, 1)
    assert not certificate.verify(-1, constraints, 0)
    negative = pc.PositivstellensatzCertificate(
        equality_cofactors=[polynomial("-1")],
        terms=[
            pc.SosPreorderTerm([0], [pc.WeightedSquare(-1, polynomial("1"))]),
            pc.SosPreorderTerm([1], [pc.WeightedSquare(1, polynomial("1"))]),
        ],
    )
    assert not negative.verify(-1, constraints, 1)
    assert certificate.equality_cofactors[0].to_expr() == E("-1")
    assert certificate.terms[0].inequalities == [0]
    assert certificate.terms[0].squares[0].weight == 1


def test_proof_complexity_positivstellensatz_preorder_product() -> None:
    pc = tcs.proof_complexity
    variables = ["x"]
    constraints = pc.SosConstraints(
        inequalities=[polynomial("x", variables), polynomial("1 - x", variables)]
    )
    certificate = pc.PositivstellensatzCertificate(
        equality_cofactors=[],
        terms=[
            pc.SosPreorderTerm(
                [0, 1], [pc.WeightedSquare(Fraction(1, 2), polynomial("x", variables))]
            )
        ],
    )
    target = polynomial("x^3/2 - x^4/2", variables)
    assert certificate.verify(target, constraints, 4)
    with pytest.raises(ValueError, match="preorder inequality indices"):
        pc.PositivstellensatzCertificate(
            equality_cofactors=[],
            terms=[pc.SosPreorderTerm([0, 0], [pc.WeightedSquare(1, polynomial("1", variables))])],
        ).verify(target, constraints, 4)


def test_proof_complexity_boolean_positivstellensatz() -> None:
    pc = tcs.proof_complexity
    constraints = pc.SosConstraints(equalities=[polynomial("x - 2", ["x"])])
    certificate = pc.PositivstellensatzCertificate(
        equality_cofactors=[polynomial("x + 1", ["x"])],
        terms=[pc.SosPreorderTerm([], [pc.WeightedSquare(1, polynomial("1", ["x"]))])],
    )
    assert not certificate.verify(-1, constraints, 2)
    assert certificate.verify_boolean_refutation(constraints, 2)
    assert not certificate.verify_boolean_refutation(constraints, 1)
    zero_weight = pc.PositivstellensatzCertificate(
        equality_cofactors=[polynomial("x + 1", ["x"])],
        terms=[
            pc.SosPreorderTerm(
                [],
                [
                    pc.WeightedSquare(1, polynomial("1", ["x"])),
                    pc.WeightedSquare(0, polynomial("1", ["x"])),
                ],
            )
        ],
    )
    assert not zero_weight.verify_boolean_refutation(constraints, 2)


def test_proof_complexity_resolution_refutation() -> None:
    pc = tcs.proof_complexity
    axioms = [[2, 1, 1], [1, -2], [-1, 2], [-1, -2], [1, 2, 3]]
    proof = [
        pc.ResolutionStep.axiom(0),
        pc.ResolutionStep.axiom(1),
        pc.ResolutionStep.resolve(0, 1, 2),
        pc.ResolutionStep.axiom(2),
        pc.ResolutionStep.axiom(3),
        pc.ResolutionStep.resolve(3, 4, 2),
        pc.ResolutionStep.resolve(5, 2, -1),
    ]
    stats = pc.verify_resolution_refutation(3, axioms, proof)
    assert (stats.size, stats.width) == (7, 2)

    tseitin = [
        pc.ResolutionStep.axiom(0),
        pc.ResolutionStep.axiom(1),
        pc.ResolutionStep.resolve(0, 1, 1),
    ]
    stats = pc.verify_resolution_refutation(1, [[1], [-1]], tseitin)
    assert (stats.size, stats.width) == (3, 1)

    for literal in (0, 3, -3):
        with pytest.raises(ValueError, match="invalid Resolution literal"):
            pc.verify_resolution_refutation(2, [[], [literal]], [pc.ResolutionStep.axiom(0)])
    with pytest.raises(ValueError, match="empty clause"):
        pc.verify_resolution_refutation(1, [[]], [])
    with pytest.raises(ValueError, match="unknown Resolution axiom"):
        pc.verify_resolution_refutation(1, [[1]], [pc.ResolutionStep.axiom(1)])
    with pytest.raises(ValueError, match="states"):
        pc.verify_resolution_refutation(
            1,
            [[], [1]],
            [pc.ResolutionStep.axiom(0)],
            limits=tcs.TcsLimits(max_states=1),
        )
    with pytest.raises(TypeError, match="ResolutionStep"):
        pc.verify_resolution_refutation(1, [[1]], [cast(proof_complexity.ResolutionStep, object())])


def test_proof_complexity_cutting_planes_refutation() -> None:
    pc = tcs.proof_complexity
    axioms = [
        pc.CuttingPlanesInequality([4], 1),
        pc.CuttingPlanesInequality([-4], -1),
    ]
    proof = [
        pc.CuttingPlanesStep.axiom(0),
        pc.CuttingPlanesStep.divide(0, 2),
        pc.CuttingPlanesStep.divide(1, 2),
        pc.CuttingPlanesStep.axiom(1),
        pc.CuttingPlanesStep.divide(3, 4),
        pc.CuttingPlanesStep.combine([(2, 2), (4, 3), (2, 1)]),
    ]
    stats = pc.verify_cutting_planes_refutation(1, axioms, proof)
    assert (stats.size, stats.rank) == (6, 2)

    large = 1 << 256
    large_axioms = [
        pc.CuttingPlanesInequality([large], 1),
        pc.CuttingPlanesInequality([-large], -1),
    ]
    large_proof = [
        pc.CuttingPlanesStep.axiom(0),
        pc.CuttingPlanesStep.divide(0, large),
        pc.CuttingPlanesStep.axiom(1),
        pc.CuttingPlanesStep.divide(2, large),
        pc.CuttingPlanesStep.combine([(1, large), (3, large)]),
    ]
    stats = pc.verify_cutting_planes_refutation(1, large_axioms, large_proof)
    assert (stats.size, stats.rank) == (5, 1)
    assert large_axioms[0].coefficients == [large]
    assert large_axioms[0].rhs == 1

    zero_rank_axioms = [
        pc.CuttingPlanesInequality([0, 0], 2),
        pc.CuttingPlanesInequality([2, -2], 2),
    ]
    zero_rank_proof = [
        pc.CuttingPlanesStep.axiom(1),
        pc.CuttingPlanesStep.divide(0, 2),
        pc.CuttingPlanesStep.axiom(0),
        pc.CuttingPlanesStep.combine([(1, 0), (2, 2)]),
    ]
    stats = pc.verify_cutting_planes_refutation(2, zero_rank_axioms, zero_rank_proof)
    assert (stats.size, stats.rank) == (4, 0)

    with pytest.raises(ValueError, match="negative Cutting Planes multiplier"):
        pc.verify_cutting_planes_refutation(
            0,
            [pc.CuttingPlanesInequality([], -1)],
            [pc.CuttingPlanesStep.axiom(0), pc.CuttingPlanesStep.combine([(0, -1)])],
        )
    with pytest.raises(ValueError, match="divide every left coefficient"):
        pc.verify_cutting_planes_refutation(
            1,
            [pc.CuttingPlanesInequality([1], 1)],
            [pc.CuttingPlanesStep.axiom(0), pc.CuttingPlanesStep.divide(0, 2)],
        )
    with pytest.raises(ValueError, match="positive constant bound"):
        pc.verify_cutting_planes_refutation(
            1,
            [pc.CuttingPlanesInequality([1], 1)],
            [pc.CuttingPlanesStep.axiom(0)],
        )
    with pytest.raises(ValueError, match="matrix entries"):
        pc.verify_cutting_planes_refutation(
            3,
            [pc.CuttingPlanesInequality([0, 0, 0], 1)],
            [pc.CuttingPlanesStep.axiom(0)],
            limits=tcs.TcsLimits(max_matrix_entries=7),
        )
    with pytest.raises(ValueError, match="operations"):
        pc.verify_cutting_planes_refutation(
            3,
            [pc.CuttingPlanesInequality([0, 0, 0], 1)],
            [pc.CuttingPlanesStep.axiom(0)],
            limits=tcs.TcsLimits(max_work=4),
        )
    with pytest.raises(TypeError, match="CuttingPlanesInequality"):
        pc.verify_cutting_planes_refutation(
            1, [cast(proof_complexity.CuttingPlanesInequality, object())], []
        )


def _exact(expression: Expr | None) -> Fraction:
    assert expression is not None
    rational = expression.as_rational()
    assert rational is not None
    return rational


def test_deterministic_ski_rental_matches_closed_form() -> None:
    for buy_cost in range(1, 7):
        model = tcs.algorithms.deterministic_ski_rental(buy_cost)
        assert (model.constraint_count, model.variable_count) == (1, buy_cost)
        certificate = tcs.algorithms.certify_competitive_ratio(model)
        expected = Fraction(2 * buy_cost - 1, buy_cost)
        assert certificate.objective_value == expected
        assert certificate.boundedness.objective_upper_bound == expected
        assert model.verify_optimality(certificate)
        assert model.verify_outcome(tcs.algorithms.LinearProgramOutcome.optimal(certificate))


def test_randomized_ski_rental_has_exact_27_over_19_primal_dual() -> None:
    model = tcs.algorithms.randomized_ski_rental(3)
    certificate = tcs.algorithms.certify_competitive_ratio(model)
    expected = Fraction(27, 19)
    assert certificate.objective_value == expected
    assert certificate.boundedness.objective_upper_bound == expected
    policy = certificate.boundedness.dual_multipliers[1:]
    assert len(policy) == 3
    assert sum(policy, Fraction(0)) == 1
    for horizon in range(1, 4):
        cost = sum(
            probability * Fraction(3 + day if day < horizon else horizon, horizon)
            for day, probability in enumerate(policy)
        )
        assert cost == expected


def test_certificate_validity_checks_reject_forgeries() -> None:
    model = tcs.algorithms.randomized_ski_rental(3)
    certificate = tcs.algorithms.certify_competitive_ratio(model)
    forged_primal = list(certificate.primal)
    forged_primal[0] += 1
    forged = tcs.algorithms.OptimalityCertificate(
        forged_primal,
        certificate.objective_value,
        certificate.boundedness.dual_multipliers,
        certificate.boundedness.objective_upper_bound,
    )
    assert not model.verify_optimality(forged)
    assert not model.verify_outcome(tcs.algorithms.LinearProgramOutcome.optimal(forged))
    zeros = [Fraction(0)] * len(certificate.boundedness.dual_multipliers)
    forged_dual = tcs.algorithms.OptimalityCertificate(
        certificate.primal,
        certificate.objective_value,
        zeros,
        certificate.boundedness.objective_upper_bound,
    )
    assert not model.verify_optimality(forged_dual)
    assert model.verify_optimality(certificate)


def test_greedy_set_cover_witness_is_harmonic() -> None:
    model = tcs.algorithms.greedy_set_cover(4)
    certificate = tcs.algorithms.certify_competitive_ratio(model)
    assert certificate.objective_value == Fraction(25, 12)
    assert certificate.primal[:4] == [Fraction(1, index + 1) for index in range(4)]


def test_online_matching_nested_and_harmonic_optima() -> None:
    for n, expected in ((1, Fraction(1)), (2, Fraction(3, 4)), (3, Fraction(13, 18))):
        nested = tcs.algorithms.certify_competitive_ratio(tcs.algorithms.online_matching_nested(n))
        relaxed = tcs.algorithms.certify_competitive_ratio(
            tcs.algorithms.online_matching_harmonic(n)
        )
        assert nested.objective_value == expected
        assert relaxed.objective_value == expected
    nested = tcs.algorithms.certify_competitive_ratio(
        tcs.algorithms.online_matching_nested(4)
    ).objective_value
    harmonic = tcs.algorithms.certify_competitive_ratio(
        tcs.algorithms.online_matching_harmonic(4)
    ).objective_value
    assert harmonic == Fraction(17, 24)
    assert nested < harmonic


def test_algorithm_limits_and_malformed_sizes_raise_value_error() -> None:
    with pytest.raises(ValueError):
        tcs.algorithms.randomized_ski_rental(0)
    with pytest.raises(ValueError):
        tcs.algorithms.randomized_ski_rental(2, limits=tcs.TcsLimits(max_matrix_entries=5))
    with pytest.raises(ValueError):
        tcs.algorithms.online_matching_nested(2, limits=tcs.TcsLimits(max_states=1))


def test_master_theorem_classifies_canonical_tolls() -> None:
    x = Expr("x")
    cases = (
        (1, "critical", None, 0),
        (x, "critical", None, 1),
        (x**2, "rational", Fraction(2), 0),
    )
    for toll, power_kind, exponent, log_power in cases:
        solution = tcs.algorithms.master_theorem(2, 2, toll, x)
        assert solution.critical_exponent == tcs.algorithms.CriticalExponent.rational(1)
        assert solution.theta.power.kind == power_kind
        if exponent is None:
            assert solution.theta.power.exponent is None
        else:
            assert solution.theta.power.exponent == exponent
        assert solution.theta.log_factor == tcs.algorithms.LogFactor.power(log_power)
    assert tcs.algorithms.master_theorem(2, 2, x**2, x).theta == tcs.algorithms.ThetaBound(
        tcs.algorithms.GrowthPower.rational(2), tcs.algorithms.LogFactor.power(0)
    )


def test_akra_bazzi_integral_matches_closed_form() -> None:
    x = Expr("x")
    solution = tcs.algorithms.master_theorem(2, 2, x, x)
    integral = solution.akra_bazzi_integral(x, "p")
    assert integral == E("log(x)")
    assert solution.akra_bazzi_expression(x, "p") == x * (1 + integral)
    halving = tcs.algorithms.master_theorem(1, 2, x, x)
    assert halving.akra_bazzi_integral(x, "p") == E("exp(log(x)) - 1")


def test_akra_bazzi_certifies_rational_and_isolated_critical_roots() -> None:
    rational_branches = [
        tcs.algorithms.RecurrenceBranch(1, Fraction(1, 8)),
        tcs.algorithms.RecurrenceBranch(Fraction(3, 2), Fraction(1, 27)),
    ]
    solution = tcs.algorithms.akra_bazzi(rational_branches, 1, "x")
    assert solution.critical_exponent == tcs.algorithms.CriticalExponent.rational(Fraction(1, 3))
    assert solution.critical_exponent.verify(rational_branches)
    assert not tcs.algorithms.CriticalExponent.rational(Fraction(1, 2)).verify(rational_branches)
    lower, upper = Fraction(7, 9), Fraction(4, 5)
    isolated_branches = [
        tcs.algorithms.RecurrenceBranch(1, Fraction(1, 2)),
        tcs.algorithms.RecurrenceBranch(1, Fraction(1, 3)),
    ]
    toll = E("x^(7/9)*log(x)^3 + x^(4/5)*log(x)^(-2)")
    solution = tcs.algorithms.akra_bazzi(isolated_branches, toll, "x")
    assert solution.critical_exponent.kind == "isolated"
    assert solution.critical_exponent.lower == lower
    assert solution.critical_exponent.upper == upper
    assert solution.critical_exponent.verify(isolated_branches)
    assert solution.theta == tcs.algorithms.ThetaBound(
        tcs.algorithms.GrowthPower.rational(upper), tcs.algorithms.LogFactor.power(-2)
    )
    integral = solution.akra_bazzi_integral("x", "p")
    assert set(integral.free_symbols()) == {E("p"), E("x")}
    with pytest.raises(ValueError):
        solution.akra_bazzi_integral("x", "x")
    with pytest.raises(ValueError):
        tcs.algorithms.akra_bazzi([], 1, "x")
    with pytest.raises(ValueError):
        tcs.algorithms.akra_bazzi([tcs.algorithms.RecurrenceBranch(0, Fraction(1, 2))], 1, "x")
    with pytest.raises(ValueError):
        tcs.algorithms.akra_bazzi(isolated_branches, E("sin(x)"), "x")


def test_chernoff_tilts_and_bounds_are_exact() -> None:
    algorithms = tcs.algorithms
    upper = algorithms.bernoulli_chernoff(4, Fraction(1, 4), 2, algorithms.Tail.Upper)
    assert upper.tilt.kind == "finite"
    assert upper.tilt.value == E("log(3)")
    assert upper.probability_upper_bound == E("exp(-2*log(2) - 2*log(2/3))")
    lower = algorithms.bernoulli_chernoff(4, Fraction(3, 4), 2, algorithms.Tail.Lower)
    assert lower.tilt.value == E("log(1/3)")
    assert lower.probability_upper_bound == upper.probability_upper_bound
    endpoint = algorithms.bernoulli_chernoff(4, Fraction(1, 3), 4, algorithms.Tail.Upper)
    assert endpoint.tilt.kind == "positive_infinity"
    assert endpoint.probability_upper_bound == E("exp(4*log(1/3))")
    impossible = algorithms.bernoulli_chernoff(
        4, Fraction(1, 3), Fraction(9, 2), algorithms.Tail.Upper
    )
    assert impossible.tilt.kind == "positive_infinity"
    assert impossible.probability_upper_bound == 0
    rademacher = algorithms.rademacher_chernoff(4, 2, algorithms.Tail.Upper)
    assert rademacher.tilt.value == E("log(3)/2")
    assert rademacher.probability_upper_bound == E("exp(-3*log(3/2) - log(1/2))")
    poisson = algorithms.poisson_chernoff(2, 1, algorithms.Tail.Lower)
    assert poisson.tilt.value == E("log(1/2)")
    assert poisson.probability_upper_bound == E("exp(-1 - log(1/2))")
    at_zero = algorithms.poisson_chernoff(2, 0, algorithms.Tail.Lower)
    assert at_zero.tilt.kind == "negative_infinity"
    assert at_zero.probability_upper_bound == E("exp(-2)")
    sub_gaussian = algorithms.sub_gaussian_chernoff(3, -6, algorithms.Tail.Lower)
    assert sub_gaussian.tilt.value == -2
    assert sub_gaussian.probability_upper_bound == E("exp(-6)")
    opposite = algorithms.sub_gaussian_chernoff(3, -6, algorithms.Tail.Upper)
    assert opposite.tilt.value == 0
    assert opposite.probability_upper_bound == 1
    with pytest.raises(ValueError):
        algorithms.bernoulli_chernoff(4, Fraction(5, 4), 4, algorithms.Tail.Upper)
    with pytest.raises(ValueError):
        algorithms.poisson_chernoff(-2, 4, algorithms.Tail.Upper)
    with pytest.raises(ValueError):
        algorithms.sub_gaussian_chernoff(-2, 4, algorithms.Tail.Upper)
    with pytest.raises(TypeError):
        algorithms.bernoulli_chernoff(4, cast(int, 0.5), 2, algorithms.Tail.Upper)


def test_local_lemma_thresholds_and_witnesses() -> None:
    algorithms = tcs.algorithms
    assert algorithms.symmetric_local_lemma(Fraction(367_879, 3_000_000), 2)
    assert not algorithms.symmetric_local_lemma(Fraction(367_880, 3_000_000), 2)
    assert algorithms.symmetric_local_lemma(0, 1_000_000)
    assert not algorithms.symmetric_local_lemma(1, 1_000_000)
    with pytest.raises(ValueError):
        algorithms.symmetric_local_lemma(Fraction(3, 8), 0, limits=tcs.TcsLimits(max_work=3))
    witness = [Fraction(1, 3), Fraction(1, 4)]
    edges = [(0, 1), (1, 0), (0, 1)]
    assert algorithms.asymmetric_local_lemma([Fraction(1, 4), Fraction(1, 6)], edges, witness)
    assert not algorithms.asymmetric_local_lemma([Fraction(1, 4), Fraction(1, 5)], edges, witness)
    assert algorithms.asymmetric_local_lemma([0], [], [0])
    with pytest.raises(ValueError):
        algorithms.asymmetric_local_lemma([Fraction(1, 4), Fraction(1, 6)], [(0, 0)], witness)
    with pytest.raises(ValueError):
        algorithms.asymmetric_local_lemma([Fraction(1, 4), Fraction(1, 6)], edges, [Fraction(1, 3)])
    with pytest.raises(ValueError):
        algorithms.asymmetric_local_lemma(
            [Fraction(1, 4), Fraction(1, 6)], edges, [Fraction(1, 3), 1]
        )


def test_shearer_positivity_and_obstructions() -> None:
    algorithms = tcs.algorithms
    path = algorithms.shearer_check(
        [Fraction(1, 5), Fraction(1, 3), Fraction(2, 5)], [(0, 1), (1, 2)]
    )
    assert path.kind == "positive"
    assert path.is_positive
    assert path.avoidance_lower_bound == Fraction(11, 75)
    assert path.vertices is None
    assert path.polynomial is None
    empty = algorithms.shearer_check([], [])
    assert empty.avoidance_lower_bound == 1
    obstruction = algorithms.shearer_check([Fraction(3, 4)] * 4, [(0, 1), (2, 3)])
    assert obstruction.kind == "non_positive"
    assert not obstruction.is_positive
    assert obstruction.vertices == [0, 1]
    assert obstruction.polynomial == Fraction(-1, 2)
    zero = algorithms.shearer_check([Fraction(1, 2)] * 2, [(0, 1)])
    assert zero.kind == "non_positive"
    assert zero.polynomial == 0
    with pytest.raises(ValueError):
        algorithms.shearer_check([0, 0, 0], [], limits=tcs.TcsLimits(max_states=7))
    with pytest.raises(ValueError):
        algorithms.shearer_check([0, 0, 0], [(2, 3)])


def test_paley_zygmund_second_moment_bound() -> None:
    algorithms = tcs.algorithms
    mean, second = Fraction(2, 3), Fraction(4, 3)
    assert _exact(algorithms.paley_zygmund_bound(mean, second, 0)) == Fraction(1, 3)
    assert _exact(algorithms.paley_zygmund_bound(mean, second, Fraction(1, 2))) == Fraction(1, 12)
    assert _exact(algorithms.paley_zygmund_bound(mean, second, 1)) == 0
    with pytest.raises(ValueError):
        algorithms.paley_zygmund_bound(mean, second, Fraction(3, 2))
    with pytest.raises(ValueError):
        algorithms.paley_zygmund_bound(2, 3, 0)
    mu = Expr("mu")
    m2 = Expr("m2")
    symbolic = algorithms.paley_zygmund_bound(mu, m2, Fraction(1, 2))
    assert set(symbolic.free_symbols()) == {m2, mu}
    expected = Expr(Fraction(1, 4)) * mu**2 * m2**-1
    assert symbolic.without_conditions() == expected.without_conditions()


def test_standard_form_lp_statuses_and_validation() -> None:
    algorithms = tcs.algorithms
    limits = algorithms.LinearProgramLimits(max_pivots=5, max_coefficient_bits=64)
    assert limits.max_variables == algorithms.LinearProgramLimits().max_variables
    assert limits.max_pivots == 5
    assert limits.max_coefficient_bits == 64
    optimal = algorithms.StandardFormLinearProgram([[1, 1]], [3], [2, 1])
    assert (optimal.constraint_count, optimal.variable_count) == (1, 2)
    outcome = optimal.solve()
    assert outcome.status == "optimal"
    assert outcome.infeasibility_certificate is None
    assert outcome.unboundedness_certificate is None
    certificate = outcome.optimal_certificate
    assert certificate is not None
    assert certificate.objective_value == 6
    assert certificate.primal[0] == 3
    assert optimal.verify_outcome(outcome)
    infeasible = algorithms.StandardFormLinearProgram([[1]], [-1], [1])
    outcome = infeasible.solve()
    assert outcome.status == "infeasible"
    assert outcome.optimal_certificate is None
    assert outcome.infeasibility_certificate is not None
    assert infeasible.verify_outcome(outcome)
    unbounded = algorithms.StandardFormLinearProgram([[0]], [0], [1])
    outcome = unbounded.solve()
    assert outcome.status == "unbounded"
    assert outcome.unboundedness_certificate is not None
    assert unbounded.verify_outcome(outcome)
    with pytest.raises(OverflowError):
        optimal.solve(limits=algorithms.LinearProgramLimits(max_variables=1))
    with pytest.raises(ValueError):
        algorithms.StandardFormLinearProgram([[1]], [], [1])
    with pytest.raises(ValueError):
        algorithms.StandardFormLinearProgram([[1, 2]], [1], [1])
