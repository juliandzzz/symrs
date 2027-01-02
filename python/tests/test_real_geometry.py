from fractions import Fraction

import pytest
from symrs import Symbol, verify
from symrs.real_geometry import (
    Eq,
    Ge,
    Gt,
    Le,
    Lt,
    Ne,
    RealFormula,
    SosCertificate,
    cad,
    characteristic_set,
    decide_real_sentence,
    decompose_sos,
    eliminate_quantifiers,
    exists,
    forall,
    sturm_habicht_count,
    tarski_query,
    wu_prove_theorem,
)


def test_sturm_and_tarski_count_distinct_roots_with_exact_signs() -> None:
    x = Symbol("x")
    polynomial = (x + 2) ** 2 * x * (x - 1)

    assert sturm_habicht_count(polynomial, x) == 3
    assert tarski_query(polynomial, "x + 1", x) == 1
    assert tarski_query(polynomial, x, x) == 0


def test_independent_quantified_boolean_combinations_keep_one_work_budget() -> None:
    x, y = Symbol("x"), Symbol("y")

    def sentence(c):
        q = Fraction(21, 16) - c * x + 3 * x**2 + Fraction(3, 2) * x * y
        return forall(y, Lt(y, 20) | forall(x, Gt(x, 1) | Lt(x) | Ge(q)))

    first, second = sentence(3), sentence(Fraction(15, 2))
    false = sentence(40)  # x=1, y=20
    assert (first & second).decide(max_steps=10_000).is_true
    assert (false | second).decide(max_steps=10_000).is_true
    assert (~first | ~second).decide(max_steps=10_000).is_false
    assert first.implies(false).decide(max_steps=10_000).is_false
    assert first.iff(second).decide(max_steps=20_000).is_true
    for pairs in (2, 4, 8):
        assert RealFormula.and_(*([first, second] * pairs)).decide(max_steps=10_000 * pairs).is_true

    assert exists(x, Lt(x)).decide().is_true
    assert exists(x, Gt(x)).decide().is_true
    assert exists(x, Lt(x) & (Gt(x) | ~first)).decide(max_steps=10_000).is_false


def test_real_formula_connectives_evaluate_exact_rational_points() -> None:
    x = Symbol("x")
    lower = RealFormula.atom(x - Fraction(1, 3), ">")
    upper = RealFormula.atom(x - Fraction(1, 2), "<")
    inside = RealFormula.and_(lower, upper)
    outside = RealFormula.or_(lower.not_(), upper.not_())

    assert inside.free_variables == ["x"]
    assert inside.evaluate({x: Fraction(2, 5)})
    assert not outside.evaluate({"x": Fraction(2, 5)})
    assert outside.evaluate({"x": Fraction(1, 3)})
    assert not inside.evaluate({"x": Fraction(1, 2)})
    with pytest.raises(TypeError, match="no implicit truth value"):
        bool(inside)


@pytest.mark.parametrize(
    ("constructor", "rhs", "inside", "outside"),
    [
        (Eq, Fraction(1, 2), Fraction(1, 2), 1),
        (Ne, 1, 0, 1),
        (Lt, 0, -1, 0),
        (Le, 1, 1, 2),
        (Gt, 0, 1, 0),
        (Ge, 1, 1, 0),
    ],
)
def test_real_formula_binary_relations_use_exact_operands(
    constructor, rhs, inside, outside
) -> None:
    formula = constructor(lhs=Symbol("x"), rhs=rhs)
    assert formula.evaluate({"x": inside})
    assert not formula.evaluate({"x": outside})


def test_real_formula_boolean_operators_and_sentence_decisions() -> None:
    positive = Gt("x")
    nonnegative = Ge("x")

    assert (positive & nonnegative).evaluate({"x": 1})
    assert not (positive & nonnegative).evaluate({"x": 0})
    assert (positive | ~nonnegative).evaluate({"x": -1})
    assert not (positive | ~nonnegative).evaluate({"x": 0})
    assert forall("x", positive.implies(nonnegative)).decide().is_true
    decision = forall("x", positive.iff(nonnegative)).decide()
    assert decision.is_false and not decision.is_true
    assert decision.evidence is not None


class _RealFormulaInput:
    def __init__(self, formula: RealFormula) -> None:
        self.formula = formula

    def to_real_formula(self) -> RealFormula:
        return self.formula


def test_real_geometry_wrappers_accept_formula_conversion_protocol() -> None:
    polynomial = _RealFormulaInput(Eq("x^2", "a"))
    sentence = forall("a", Ge("a").implies(exists("x", polynomial)))
    assert decide_real_sentence(_RealFormulaInput(sentence)).is_true

    quantified = exists("x", polynomial)
    for result in (
        quantified.eliminate_quantifiers(),
        eliminate_quantifiers(_RealFormulaInput(quantified)),
    ):
        assert result.free_variables == ["a"]
        assert result.evaluate({"a": 0})
        assert not result.evaluate({"a": -1})


def test_cad_exposes_certified_irrational_samples_and_signs() -> None:
    polynomial = "x^2 - 2"
    decomposition = cad([polynomial], ["x"])
    assert cad([], ["x"]).variable_order == ["x"]
    sections_and_sectors = decomposition.cells_at(1)

    assert decomposition.variable_order == ["x"]
    assert decomposition.root.kind == "root"
    assert len(decomposition.root.children) == len(sections_and_sectors) == 5
    assert [cell.dimension for cell in sections_and_sectors] == [1, 0, 1, 0, 1]
    assert [cell.signs for cell in sections_and_sectors] == [[1], [0], [-1], [0], [1]]
    positive_root_cell = sections_and_sectors[3]
    assert positive_root_cell.kind == "section"
    sample = dict(positive_root_cell.sample)
    coordinate = sample["x"]
    lower, upper = coordinate.isolating_interval
    assert isinstance(lower, Fraction) and isinstance(upper, Fraction)
    assert lower < upper
    assert RealFormula.atom(polynomial, "==").evaluate(sample)
    assert RealFormula.atom("x", ">").evaluate(sample)


def test_decide_handles_alternation_and_evidence() -> None:
    cubic = RealFormula.forall("a", RealFormula.exists("x", RealFormula.atom("x^3 - a", "==")))
    assert decide_real_sentence(cubic).is_true

    no_sqrt_two = RealFormula.forall("x", RealFormula.atom("x^2 - 2", "!="))
    decision = decide_real_sentence(no_sqrt_two)
    assert not decision
    evidence = decision.evidence
    assert evidence is not None and len(evidence) == 1
    _, counterexample = evidence[0]
    assert RealFormula.atom("x^2 - 2", "==").evaluate({"x": counterexample})


def test_qe_preserves_exact_free_coordinate_boundary() -> None:
    formula = RealFormula.exists("x", RealFormula.atom("x^2 - a", "=="))
    eliminated = eliminate_quantifiers(formula)

    assert eliminated.free_variables == ["a"]
    assert eliminated.evaluate({"a": Fraction(1, 3)})
    assert eliminated.evaluate({"a": 0})
    assert not eliminated.evaluate({"a": Fraction(-1, 3)})


def test_sos_uses_exact_gram_coefficients_and_rejects_indefiniteness() -> None:
    third = Fraction(1, 3)
    basis = [[0], [1]]
    certificate = SosCertificate.from_gram(["x"], basis, [[third, third], [third, third]])
    x = Symbol("x")

    assert certificate is not None
    assert certificate.basis_size == 2
    assert certificate.verify(third * (x + 1) ** 2)
    assert certificate.weighted_squares == [(third, x + 1)]
    assert not certificate.verify(x)
    assert SosCertificate.from_gram(["x"], basis, [[0, 1], [1, 1]]) is None


def test_real_geometry_shares_the_verification_sos_engine() -> None:
    assert SosCertificate is verify.SosCertificate
    assert decompose_sos is verify.decompose_sos

    polynomial = "x^4 + y^4 - x^2*y^2"
    certificate = decompose_sos(polynomial, options=verify.SosOptions())
    assert isinstance(certificate, SosCertificate)
    assert certificate.verify(polynomial)
    proof = verify.ProofCertificate.from_sos(polynomial, certificate)
    assert verify.verify_certificate(proof).kind == "positivstellensatz_sos"
    assert decompose_sos("x^2 - 2") is None


def test_wu_proof_exposes_its_nondegeneracy_conditions() -> None:
    hypotheses = ["(x - a)^2 - (x + a)^2"]
    variables = ["a", "x"]
    a = Symbol("a")

    chain = characteristic_set(hypotheses, variables)
    assert len(chain.equations) == 1
    assert chain.non_degeneracy_conditions == [a]

    proof = wu_prove_theorem(hypotheses, "x", variables)
    assert proof.status == "proved"
    assert proof.non_degeneracy_conditions == [a]
    assert proof.characteristic_set is not None
    assert proof.characteristic_set.equations == chain.equations
    assert proof.counterexample is None


def test_wu_distinguishes_a_disproof_from_an_undetermined_implication() -> None:
    variables = ["x", "y"]
    disproof = wu_prove_theorem(["x"], "y", variables)
    assert disproof.status == "disproved"
    assert disproof.counterexample is not None
    point = dict(disproof.counterexample)
    assert RealFormula.atom("x", "==").evaluate(point)
    assert RealFormula.atom("y", "!=").evaluate(point)
    assert wu_prove_theorem(["x^2 + y^2"], "y", variables).status == "undetermined"


def test_real_geometry_rejects_invalid_polynomial_formula_and_gram_inputs() -> None:
    with pytest.raises(ValueError, match="nonzero polynomial"):
        sturm_habicht_count(0, "x")
    with pytest.raises(ValueError, match="relation must be"):
        RealFormula.atom("x", "~=")
    with pytest.raises(ValueError, match="no free variables"):
        decide_real_sentence(RealFormula.atom("x", "=="))
    with pytest.raises(ValueError):
        Eq("sin(x)", "sin(x)")
    with pytest.raises(TypeError, match="expected symrs"):
        Eq("x", rhs=None)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="Gram matrix dimensions"):
        SosCertificate.from_gram(["x"], [[0], [1]], [[1]])


def test_real_formula_rejects_excessive_nesting_during_construction() -> None:
    formula = RealFormula.atom("x", "==")
    with pytest.raises(ValueError, match="formula depth"):
        for _ in range(300):
            formula = formula.not_()


def test_real_formula_iff_rejects_oversized_conjunction_before_copying() -> None:
    # Empty conjunction nodes keep the operands cheap to allocate.
    formula = RealFormula.and_(*([RealFormula.and_()] * 250_000))
    with pytest.raises(ValueError, match="formula size exceeds"):
        formula.iff(formula)
