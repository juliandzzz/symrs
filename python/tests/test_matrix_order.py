from fractions import Fraction

import pytest
from symrs import S
from symrs.ml import matrix_calc as _mc

BlockMatrix = _mc.BlockMatrix
Dimension = _mc.Dimension
MatrixExpr = _mc.MatrixExpr
MatrixSymbol = _mc.MatrixSymbol
Shape = _mc.Shape
TraceSosCertificate = _mc.TraceSosCertificate
prove_loewner = _mc.prove_loewner
prove_operator_jensen = _mc.prove_operator_jensen
prove_operator_order = _mc.prove_operator_order
prove_pd = _mc.prove_pd
prove_psd = _mc.prove_psd
verify_singular_perturbation_bound = _mc.verify_singular_perturbation_bound
verify_spectral_bound = _mc.verify_spectral_bound
verify_von_neumann_bound = _mc.verify_von_neumann_bound


def test_rank_update_inverse_square_root_order_is_certified_dimension_free():
    n, k = Dimension.named("n"), Dimension.named("k")
    a = MatrixSymbol("A", n, n, spd=True)
    x = MatrixSymbol("X", n, k)
    a2 = a.matrix_power(2)
    s = x.matmul(x.transpose()).plus(a2)

    lower = s.matrix_power(Fraction(-1, 2))
    upper = a.inverse()
    proof = prove_loewner(lower, upper)

    assert proof is not None
    assert proof.rule == "PowerComposition"
    assert proof.premises[1].rule == "OperatorAntitone"
    assert "Structural matrix order" in proof._repr_html_()
    assert prove_loewner(upper, lower) is None


def test_operator_rules_check_their_domains_and_directions():
    n = Dimension.named("n")
    a = MatrixSymbol("A", n, n, spd=True)
    b = MatrixSymbol("B", n, n, psd=True)
    c = MatrixSymbol("C", n, n)

    half = Fraction(1, 2)
    monotone = prove_operator_order("log", a, c, assumptions=[(a, c)])
    assert monotone is not None and monotone[0] == "increasing"
    assert prove_operator_order(2, a, c, assumptions=[(a, c)]) is None
    concave = prove_operator_jensen(half, a, b, half)
    convex = prove_operator_jensen(2, a, b, half)
    assert concave is not None and concave[0] == "concave"
    assert convex is not None and convex[0] == "convex"
    assert prove_operator_jensen("log", a, b, half) is None


def test_schur_proof_requires_transposed_blocks_and_strict_pivot():
    m, n = Dimension.named("m"), Dimension.named("n")
    a = MatrixSymbol("A", m, m, spd=True)
    b = MatrixSymbol("B", m, n)
    c = MatrixSymbol("C", n, m)
    base = b.transpose().matmul(a.inverse().matmul(b))
    pd = base.plus(MatrixExpr.identity(n))

    strict = prove_pd(BlockMatrix([[a, b], [b.transpose(), pd]]))
    assert strict is not None and strict.rule == "SchurComplement"
    assert prove_psd(BlockMatrix([[a, b], [b.transpose(), base]])) is not None
    assert prove_pd(BlockMatrix([[a, b], [b.transpose(), base]])) is None
    assert prove_psd(BlockMatrix([[a, b], [c, base]])) is None


def test_dilation_cad_detects_the_rectangular_zero_eigenvalue():
    s = S("s")
    n, m = Dimension.named("n"), Dimension.named("m")
    square = verify_spectral_bound(Shape.square(n), s, 1, s * s, bounds=(2, None), dilation=True)
    rectangular = verify_spectral_bound(Shape(n, m), s, 1, s * s, bounds=(2, None), dilation=True)

    assert square.status == "verified"
    assert rectangular.status == "counterexample"
    assert rectangular.counterexample is not None
    assert float(rectangular.counterexample[0]) == 0.0


def test_von_neumann_bound_is_lifted_from_an_exact_cad_decision():
    s, t = S("s", "t")

    assert verify_von_neumann_bound(s, t, (s * s + t * t) / 2).status == "verified"
    failure = verify_von_neumann_bound(s, t, 3, left_bounds=(2, 2), right_bounds=(2, 2))
    assert failure.status == "counterexample"
    assert failure.counterexample is not None
    assert [float(value) for value in failure.counterexample] == [2.0, 2.0]


def test_trace_sos_checks_an_expanded_quartic_against_a_singular_gram():
    n = Dimension.named("n")
    x = MatrixSymbol("X", n, n)
    y = MatrixSymbol("Y", n, n)
    a, b = x.matmul(y), y.matmul(x)
    target = a.transpose().matmul(a).trace().plus(b.transpose().matmul(b).trace())
    target = target.plus(a.transpose().matmul(b).trace().scale(-2))

    proof = TraceSosCertificate.from_gram([a, b], [[1, -1], [-1, 1]])
    assert proof is not None and proof.verify(target)
    assert proof.weighted_squares[0][0] == Fraction(1)
    assert not proof.verify(target.scale(2))
    assert TraceSosCertificate.from_gram([a, b], [[1, 0], [0, -1]]) is None
    with pytest.raises(ValueError, match="nonnegative rational weight"):
        TraceSosCertificate([(-1, a)])


def test_weyl_and_mirsky_have_different_sharp_cad_bounds():
    a, b = S("gap_a", "gap_b")
    assert (
        verify_singular_perturbation_bound([a, b], 2 * a * b, 1, 1, norm="frobenius").status
        == "verified"
    )
    result = verify_singular_perturbation_bound([a, b], 2 * a * b, 1, 1)
    assert result.status == "counterexample"
    assert result.counterexample is not None


def test_prove_loewner_normalizes_identity_powers_and_inverses() -> None:
    m, n = Dimension.named("m"), Dimension.named("n")
    x = MatrixSymbol("X", m, n)
    ident = MatrixExpr.identity(m)
    shifted = x @ x.T + ident
    assert prove_loewner(shifted ** Fraction(-1, 2), ident) is not None
    assert prove_loewner(shifted ** Fraction(-1, 2), ident.inverse()) is not None
    assert prove_loewner(ident, shifted ** Fraction(1, 2)) is not None
    assert prove_loewner(shifted ** Fraction(1, 2), ident) is None
