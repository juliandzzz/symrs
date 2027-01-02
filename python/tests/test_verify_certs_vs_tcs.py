"""Python round-trips for exact verification certificates and virtual substitution."""

from fractions import Fraction
from itertools import combinations

import pytest
from symrs import I, Matrix, Symbol, tcs, verify
from symrs.real_geometry import RealAlgebraic, RealFormula


def test_sos_and_putinar_replay_and_export():
    target = "(2/3)*(x^2 + x*y - y^2)^2"
    sos = verify.decompose_sos(target)
    assert sos is not None
    unconstrained = verify.ProofCertificate.from_sos(target, sos)
    assert verify.verify_certificate(unconstrained).statistics == {
        "inequalities": 0,
        "equalities": 0,
    }
    with pytest.raises(ValueError, match="identity does not hold"):
        verify.ProofCertificate.from_sos("x^2 + 1", sos)

    target = "1 - x^2 - y^2 + x*y"
    inequalities = ["1 - x^2 - y^2"]
    equalities = ["y"]
    putinar = verify.putinar_certificate(target, inequalities, equalities, max_degree=2)
    assert putinar is not None
    constrained = verify.ProofCertificate.from_putinar(target, inequalities, equalities, putinar)
    audit = verify.verify_certificate(constrained)
    assert isinstance(audit, verify.CertificateAudit)
    assert audit.statistics == {"inequalities": 1, "equalities": 1}
    assert "Verified certificate" in audit._repr_html_()
    with pytest.raises(ValueError, match="counts differ"):
        verify.ProofCertificate.from_putinar(target, inequalities, [], putinar)

    for proof in (unconstrained, constrained):
        assert proof.kind == "positivstellensatz_sos"
        assert "ProofCertificate" in proof._repr_html_()
        assert r"\sigma_0" in proof._repr_latex_()
        lean = verify.export_lean4(proof)
        coq = verify.export_coq(proof)
        isabelle = verify.export_isabelle(proof)
        assert lean.startswith("import Mathlib") and "theorem symrs_certificate" in lean
        assert coq.startswith("From Coq Require Import") and "Theorem symrs_certificate" in coq
        assert (
            isabelle.startswith("theory Symrs_Certificate")
            and "theorem symrs_certificate" in isabelle
        )
        assert all("h_identity" in script for script in (lean, coq, isabelle))


def test_decompose_sos_accepts_polynomials_and_replays_matrix_rows():
    x = Symbol("x")
    square = (x**2).to_polynomial()
    scalar = verify.decompose_sos(target=square)
    assert scalar is not None and scalar.verify(x**2)
    matrix = Matrix([[x**2, x], [x, 1]])
    rows = [[square, x], [x, 1]]
    for target in (matrix, rows):
        cert = verify.decompose_sos(target, options=verify.SosOptions())
        assert cert is not None and cert.verify(matrix) and cert.verify(rows)
        proof = verify.ProofCertificate.from_sos(target, cert)
        assert verify.verify_certificate(proof).kind == "positivstellensatz_sos"
    with pytest.raises(ValueError, match="square matrix"):
        verify.decompose_sos([[1, 2]])
    with pytest.raises(TypeError, match="row"):
        verify.decompose_sos([x**2, x**2])  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("mode", ["chordal", "dense"])
@pytest.mark.parametrize("hermitian", [False, True], ids=["diagonal", "hermitian"])
def test_matrix_preordering_product_replays(mode, hermitian):
    z = Symbol("z")
    a, b = (z - 6) * (z - 20), (z - 42) * (z - 72)
    p = a * b
    target = Matrix([[p, I * p], [-I * p, p]]) if hermitian else Matrix([[1, 0], [0, p]])
    options = verify.SosOptions(preordering=True, tssos=mode)
    cert = verify.putinar_certificate(target, (a, b), (), 6, options=options)
    assert cert is not None and cert.verify(target, (a, b), ())
    assert cert.degree_bound == 6
    assert [indices for indices, _ in cert.product_multipliers] == [[0, 1]]
    proof = verify.ProofCertificate.from_putinar(target, (a, b), (), cert)
    assert verify.verify_certificate(proof).statistics == {"inequalities": 2, "equalities": 0}
    assert not cert.verify(target, (a, b + 1), ())


@pytest.mark.parametrize("mode", ["auto", "dense", "chordal", "components"])
@pytest.mark.parametrize("degree", [1, 3, 7])
def test_polynomial_hermitian_preordering_replays(mode, degree):
    z = Symbol("z")
    a, b = (z - 6) * (z - 20), (z - 42) * (z - 72)
    generators = (a, b) if degree == 1 else (a, b, z + 5)
    p = a * b if degree == 1 else a * b * (z + 5)
    column = [z**degree, -I]
    row = [z**degree, I]
    if degree > 1:
        column.append(z + 1)
        row.append(z + 1)
    target = Matrix([[p * u * v for v in row] for u in column])
    bound = 2 * degree + 2 + (4 if degree == 1 else 5)
    options = verify.SosOptions(preordering=True, tssos=mode, max_steps=50_000)
    cert = verify.putinar_certificate(target, generators, (), bound, options=options)
    assert cert is not None and cert.verify(target, generators, ())
    assert cert.degree_bound == bound
    assert [indices for indices, _ in cert.product_multipliers] == [list(range(len(generators)))]
    proof = verify.ProofCertificate.from_putinar(target, generators, (), cert)
    assert verify.verify_certificate(proof).statistics["inequalities"] == len(generators)
    assert not cert.verify(target, (a + 1, *generators[1:]), ())


def test_matrix_gram_distinguishes_unconstrained_parameters_from_vector_coordinates():
    z, x = Symbol("z"), Symbol("x")
    a, b = z - 1, z + 2
    p = a * b
    target = Matrix([[p * x**2, p * x], [p * x, p]])
    options = verify.SosOptions(preordering=True, max_columns=3, max_steps=5_000)
    cert = verify.putinar_certificate(target, (a, b), (), 6, options=options)
    assert cert is not None and cert.verify(target, (a, b), ())


@pytest.mark.parametrize("mode", ["auto", "dense", "chordal", "components"])
def test_hermitian_null_direction_detects_rational_perturbation(mode):
    z = Symbol("z")
    a, b = (z - 6) * (z - 20), (z - 42) * (z - 72)
    p = a * b
    target = Matrix([[p * z**2, I * p * z], [-I * p * z, p - Fraction(1, 10**24)]])
    options = verify.SosOptions(preordering=True, tssos=mode, max_steps=50_000)
    # At z=1 both generators are positive, but the determinant is -p/10**24.
    assert verify.putinar_certificate(target, (a, b), (), 8, options=options) is None


def test_round_gram_recovers_exact_positive_rational_identity():
    polynomial = "1 + x^4"
    basis = [[0], [1], [2]]
    approximate = [[0.99999, 0.00001, -0.03126], [0.0, 0.06247, 0.0], [-0.03124, 0.0, 1.00001]]

    sos = verify.round_gram(polynomial, ["x"], basis, approximate)
    assert sos is not None
    assert sos.basis_size == len(basis)
    assert all(isinstance(weight, Fraction) and weight > 0 for weight, _ in sos.weighted_squares)
    assert sos.verify(polynomial)
    assert verify.verify_certificate(verify.ProofCertificate.from_sos(polynomial, sos)).kind == (
        "positivstellensatz_sos"
    )
    coarse = verify.round_gram(polynomial, ["x"], basis, approximate, max_precision_bits=0)
    assert coarse is not None and len(coarse.weighted_squares) == 2 and coarse.verify(polynomial)
    with pytest.raises(ValueError, match="finite"):
        verify.round_gram("x^2 + 1", ["x"], [[0], [1]], [[1.0, float("nan")], [0.0, 1.0]])


@pytest.mark.parametrize(
    ("polynomial", "satisfying_parameter", "failing_parameter"),
    [("a*x - 1", 1, 0), ("x^2 - a", 2, 0), ("x*(x^2 - a)", 2, 0)],
    ids=["linear", "quadratic", "reducible-cubic"],
)
def test_virtual_substitution_leaves_an_exact_parameter_condition(
    polynomial, satisfying_parameter, failing_parameter
):
    matrix = RealFormula.eq(polynomial) & RealFormula.gt("x")
    condition = verify.eliminate_exists(matrix, "x")
    assert condition.free_variables == ["a"]
    assert condition.evaluate({"a": satisfying_parameter})
    assert not condition.evaluate({"a": failing_parameter})


@pytest.mark.parametrize(
    "polynomial",
    ["2*x - 3", "x^2 - 2", "x*(x^2 - 2)"],
    ids=["linear", "quadratic", "reducible-cubic"],
)
def test_virtual_substitution_witness_replays_exactly(polynomial):
    matrix = RealFormula.eq(polynomial) & RealFormula.gt("x", 1)
    witness = verify.find_univariate_witness(matrix, "x")
    assert isinstance(witness, RealAlgebraic)
    assert matrix.evaluate({"x": witness})
    assert RealFormula.lt("x", 2).evaluate({"x": witness})
    assert verify.find_univariate_witness(matrix & RealFormula.gt("x", 2), "x") is None


def test_virtual_substitution_preserves_symbol_assumptions_and_reports_unsupported_inputs():
    x = Symbol("x", positive=True)
    matrix = RealFormula.eq(x, -1)
    assert not bool(verify.eliminate_exists(matrix, x))
    assert verify.find_univariate_witness(matrix, x) is None

    with pytest.raises(ValueError, match="cubic"):
        verify.eliminate_exists(RealFormula.eq("x^3 - 2"), "x")
    with pytest.raises(ValueError, match="conjunction"):
        verify.find_univariate_witness(RealFormula.eq("x") | RealFormula.eq("x - 1"), "x")


def test_k4_three_noncolorability_round_trips_to_independent_lean_proof():
    # The colors are cube roots of unity; the edge equation rules out equal colors.
    variables = [f"x{i}" for i in range(4)]
    axioms = [f"{v}^3 - 1" for v in variables]
    axioms += [f"{u}^2 + {u}*{v} + {v}^2" for u, v in combinations(variables, 2)]
    certificate = tcs.proof_complexity.search_nullstellensatz(variables, axioms, 6)
    assert certificate is not None
    assert certificate.verify(variables, axioms, 6)

    proof = certificate.to_proof_certificate()
    assert isinstance(proof, verify.ProofCertificate)
    audit = verify.verify_certificate(proof)
    assert audit.kind == proof.kind == "nullstellensatz"
    assert audit.statistics == {"generators": 10}
    lean = verify.export_lean4(proof)
    assert "theorem symrs_certificate" in lean and "False := by" in lean
    assert certificate.export_lean4() == lean
    assert certificate.export_coq() == verify.export_coq(proof)
    assert certificate.export_isabelle() == verify.export_isabelle(proof)

    unbound = tcs.proof_complexity.NullstellensatzCertificate(certificate.cofactors)
    assert unbound.verify(variables, axioms, 6)
    assert unbound.to_proof_certificate() is None
    with pytest.raises(ValueError, match="without axioms"):
        unbound.export_lean4()
