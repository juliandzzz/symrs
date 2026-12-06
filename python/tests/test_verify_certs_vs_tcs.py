"""Python round-trips for exact verification certificates and virtual substitution."""

from fractions import Fraction
from itertools import combinations

import pytest
from symrs import Symbol, tcs, verify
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
    assert verify.round_gram(polynomial, ["x"], basis, approximate, max_precision_bits=0) is None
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
