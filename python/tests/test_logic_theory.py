"""Exercise exact decisions, witnesses and certificates in the native logic domains."""

from __future__ import annotations

from fractions import Fraction
from importlib import import_module
from typing import cast

import pytest
from symrs import E, Matrix, polynomial
from symrs.logic import BoolExpr, LogicLimits, automata, lambda_calc, qe, rewriting, sequent


def test_theory_namespaces_are_importable() -> None:
    for name, namespace in [
        ("qe", qe),
        ("sequent", sequent),
        ("rewriting", rewriting),
        ("lambda_calc", lambda_calc),
        ("automata", automata),
    ]:
        assert import_module(f"symrs.logic.{name}") is namespace


def test_presburger_projects_affine_equality_to_congruence() -> None:
    term = qe.LinearTerm
    formula = qe.PresburgerFormula
    scale = 2**190 + 19
    quantified = formula.exists("x", formula.eq(term(coefficients={"x": -scale, "y": 1}), term()))

    projected = qe.eliminate_presburger(quantified)
    y = term.variable("y")

    for value in (0, -scale, 2 * scale, scale + 1):
        fiber = formula.exists("y", projected & formula.eq(y, term(value)))
        assert qe.decide_presburger(fiber) is (value % scale == 0)


def test_presburger_witnesses_are_exact_and_follow_binder_order() -> None:
    term = qe.LinearTerm
    formula = qe.PresburgerFormula
    bound = -(2**220) + 13
    x_fixed = formula.eq(term.variable("x"), term(bound))
    y_depends_on_x = formula.eq(term(-2, {"y": 1, "x": -1}), term())
    sentence = formula.exists("x", formula.exists("y", x_fixed & y_depends_on_x))

    assert qe.existential_witness(sentence) == bound
    assert qe.existential_witnesses(sentence) == [("x", bound), ("y", bound + 2)]
    impossible = formula.exists("x", x_fixed & ~x_fixed)
    assert qe.existential_witness(impossible) is None
    assert not qe.decide_presburger(impossible)


def test_acf_elimination_preserves_constructible_fibers() -> None:
    formula = qe.AcfFormula
    x, y = E("x"), E("y")
    affine_fiber = polynomial(x * y - 1, [x, y])
    assert formula.eq(affine_fiber).polynomial is not None

    projected = qe.eliminate_acf(formula.exists(x, formula.eq(affine_fiber)))

    assert not qe.decide_acf(formula.exists(y, formula.eq(y) & projected))
    assert qe.decide_acf(formula.forall(y, formula.ne(y).implies(projected)))
    assert qe.decide_acf(formula.exists(x, formula.eq(x**2 + 1)))


def test_qbf_certificates_distinguish_reversed_quantifiers() -> None:
    x, y = BoolExpr.var("x"), BoolExpr.var("y")
    q = qe.QbfFormula
    same = q.matrix(x.equivalent(y))
    true_formula = q.forall("x", q.exists("y", same))
    false_formula = q.exists("y", q.forall("x", same))

    verifier = qe.decide_qbf(true_formula)
    falsifier = qe.decide_qbf(false_formula)

    assert verifier.value and not falsifier.value
    assert qe.verify_qbf_certificate(true_formula, verifier)
    assert qe.verify_qbf_certificate(false_formula, falsifier)
    assert not qe.verify_qbf_certificate(false_formula, verifier)
    moves = verifier.strategy.moves
    assert moves is not None
    assert [choice for choice, _ in moves] == [0, 1]


def test_craig_interpolation_reuses_the_propositional_formula_type() -> None:
    p, q, r = (BoolExpr.var(name) for name in ("p", "q", "r"))
    premise, conclusion = p & q, q | r

    interpolant = qe.craig_interpolant(premise, conclusion)

    assert interpolant == q
    assert qe.verify_interpolant(premise, conclusion, interpolant)
    assert not qe.verify_interpolant(premise, conclusion, premise)
    with pytest.raises(ValueError, match="does not entail"):
        qe.craig_interpolant(p, q)


def test_logic_limits_and_invalid_inputs_are_not_decisions() -> None:
    term = qe.LinearTerm
    formula = qe.PresburgerFormula
    open_formula = formula.lt(term.variable("x"), term())
    limits = LogicLimits(max_steps=0)
    assert limits.max_steps == 0 and limits.max_depth > 0

    with pytest.raises(ValueError, match="limit exceeded"):
        qe.decide_presburger(formula.exists("x", open_formula), limits=limits)
    with pytest.raises(ValueError, match="free"):
        qe.decide_presburger(open_formula)
    with pytest.raises(TypeError):
        term(cast(int, object()))


def test_unification_composes_an_idempotent_most_general_substitution() -> None:
    term = rewriting.Term
    x, y = term.var("x"), term.var("y")
    a = term.constant("a")
    left = term.app("f", [x, y])
    right = term.app("f", [y, a])

    bindings = rewriting.unify(left, right)

    assert bindings == {"x": a, "y": a}
    assert rewriting.substitute(left, bindings) == rewriting.substitute(right, bindings)
    assert all(rewriting.substitute(value, bindings) == value for value in bindings.values())
    with pytest.raises(ValueError, match="occurs"):
        rewriting.unify(x, term.app("f", [x]))


def test_lpo_and_kbo_certify_the_same_decreasing_rule() -> None:
    term = rewriting.Term
    x = term.var("x")
    fx = term.app("f", [x])
    rule = rewriting.Rule(fx, x)

    for order in (rewriting.ReductionOrder.lpo(["f"]), rewriting.ReductionOrder.kbo(1, [("f", 1)])):
        assert order.greater(fx, x)
        assert not order.greater(x, fx)
        assert order.certifies_termination([rule])


def test_group_completion_derives_right_inverse_from_left_axioms() -> None:
    term = rewriting.Term
    x, y, z = (term.var(name) for name in ("x", "y", "z"))
    identity = term.constant("e")

    def mul(left: rewriting.Term, right: rewriting.Term) -> rewriting.Term:
        return term.app("mul", [left, right])

    def inv(value: rewriting.Term) -> rewriting.Term:
        return term.app("inv", [value])

    axioms = [
        (mul(identity, x), x),
        (mul(inv(x), x), identity),
        (mul(mul(x, y), z), mul(x, mul(y, z))),
    ]
    limits = LogicLimits(max_steps=20_000_000)
    order = rewriting.ReductionOrder.lpo(["inv", "mul", "e"])
    outcome = rewriting.complete(axioms, order, limits=limits)

    rules = outcome.rules
    assert outcome.is_convergent and rules is not None
    assert rewriting.check_confluence(rules, order, limits=limits).is_confluent
    assert rewriting.normalize(mul(x, inv(x)), rules) == identity


def test_nonconfluence_reports_the_diverging_critical_pair() -> None:
    a, b, c = (rewriting.Term.constant(name) for name in ("a", "b", "c"))
    rules = [rewriting.Rule(a, b), rewriting.Rule(a, c)]
    order = rewriting.ReductionOrder.lpo(["a", "b", "c"])

    verdict = rewriting.check_confluence(rules, order)

    pair = verdict.pair
    assert verdict.kind == "non_confluent" and pair is not None
    assert pair.position == []
    assert {verdict.left_normal_form, verdict.right_normal_form} == {b, c}


def test_regex_derivatives_and_dfa_product_use_unicode_character_classes() -> None:
    regex = automata.Regex
    a, beta, extra = (regex.literal(char) for char in ("a", "β", "λ"))
    language = regex.concat([a.star(), beta])
    unfolded = regex.union([beta, regex.concat([a, language])])
    larger = regex.union([language, extra])

    assert language.derivative("β").nullable
    assert language.derivative("a").is_match("aβ")
    dfa = language.to_dfa()
    after_a = dfa.transition(dfa.start_state, "a")
    assert after_a is not None
    after_beta = dfa.transition(after_a, "β")
    assert after_beta is not None and dfa.is_accepting(after_beta)
    assert dfa.is_match("aaaβ") and not dfa.is_match("aaa")
    assert language.counterexample(unfolded) is None
    witness = language.counterexample(larger)
    assert witness == "λ"
    assert not dfa.is_match(witness) and larger.to_dfa().is_match(witness)
    assert language.counterexample_on(larger, "aβ") is None


def test_weighted_automata_minimize_to_hankel_rank_exactly() -> None:
    automaton = automata.WeightedAutomaton
    half, third = Fraction(1, 2), Fraction(1, 3)
    redundant = automaton([1, 1, 1], {"a": [[half, 0, 0], [0, third, 0], [0, 0, 7]]}, [1, 1, 0])
    different = automaton([1, 1], {"a": [[Fraction(1, 4), 0], [0, third]]}, [1, 1])

    minimal = redundant.minimize()

    weight = redundant.word_weight
    assert weight("") * weight("aa") - weight("a") ** 2 == Fraction(1, 36)
    assert redundant.dimension == 3 and minimal.dimension == 2
    assert minimal.equivalent(redundant)
    assert minimal.word_weight("aa") == Fraction(13, 36)
    assert minimal.word_weight("b") == 0
    assert redundant.distinguishing_word(minimal) is None
    assert not minimal.equivalent(different)
    assert minimal.distinguishing_word(different) == "a"


def test_weighted_automata_accept_exact_matrix_transitions() -> None:
    automaton = automata.WeightedAutomaton
    transition = Matrix([[Fraction(2, 3)]])

    geometric = automaton([1], {"a": transition}, [Fraction(3, 5)])

    assert geometric.transition("a") == [[Fraction(2, 3)]]
    assert geometric.word_weight("aa") == Fraction(4, 15)
    rectangular_empty = Matrix.zeros(0, 1)
    assert rectangular_empty.shape == (0, 1)
    with pytest.raises(ValueError):
        automaton([], {"a": rectangular_empty}, [])

    guarded_empty = Matrix([]) * (1 / E("x"))
    with pytest.raises(TypeError, match="domain conditions"):
        automaton([], {"a": guarded_empty}, [])
    with pytest.raises(TypeError, match="exact rational"):
        automaton([1], {"a": Matrix([[E("x")]])}, [1])


@pytest.mark.parametrize("calculus", ["classical", "intuitionistic", "K", "T", "S4", "S5"])
def test_sequent_proofs_replay_in_each_calculus(calculus: str) -> None:
    formula, goal, logic = sequent.Formula, sequent.Sequent.goal, sequent.SequentLogic
    p, q = formula.atom("p"), formula.atom("q")
    box, diamond, imp = formula.box, formula.diamond, formula.imp
    system, theorem = {
        "classical": (logic.Classical, p | ~p),
        "intuitionistic": (logic.Intuitionistic, imp(p & q, q & p)),
        "K": (logic.K, imp(box(imp(p, q)), imp(box(p), box(q)))),
        "T": (logic.T, imp(box(p), p)),
        "S4": (logic.S4, imp(box(p), box(box(p)))),
        "S5": (logic.S5, imp(diamond(p), box(diamond(p)))),
    }[calculus]
    judgment = goal(theorem)

    result = sequent.decide(judgment, system)

    proof = result.proof
    assert result.is_proof and proof is not None and result.countermodel is None
    assert proof.conclusion == judgment
    assert sequent.verify_proof(judgment, proof, system)


def test_modal_countermodel_checks_truth_and_frame_class() -> None:
    formula, logic = sequent.Formula, sequent.SequentLogic
    p = formula.atom("p")
    axiom_t = formula.imp(formula.box(p), p)
    goal = sequent.Sequent.goal(axiom_t)

    model = sequent.decide(goal, logic.K).countermodel

    assert model is not None and model.worlds > model.root
    assert sequent.verify_frame(model, logic.K)
    assert not sequent.verify_frame(model, logic.T)
    assert sequent.verify_countermodel(goal, model, logic.K)
    assert not sequent.evaluate_kripke(axiom_t, model, model.root, logic.K)
    reflexive = sequent.KripkeModel([[True]], [[]])
    assert not sequent.verify_countermodel(goal, reflexive, logic.T)

    proof = sequent.prove(goal, logic.T)
    assert proof is not None and not proof.premises
    rule = proof.rule
    assert isinstance(rule, sequent.InferenceRule.Modal)
    assert any(isinstance(step, sequent.ModalStep.Propagate) for step in rule.steps)
    assert not sequent.verify_proof(goal, proof, logic.K)


def test_g4ip_countermodel_refutes_excluded_middle() -> None:
    p = sequent.Formula.atom("p")
    goal = sequent.Sequent.goal(p | ~p)
    logic = sequent.SequentLogic.Intuitionistic

    model = sequent.decide(goal, logic).countermodel

    assert model is not None
    assert sequent.verify_countermodel(goal, model, logic)


def test_lambda_beta_trace_avoids_variable_capture() -> None:
    term = lambda_calc.LambdaTerm
    x, y = term.var("x"), term.var("y")
    redex = term.app(term.abs("x", term.abs("y", x)), y)

    trace = lambda_calc.reduce_trace(
        redex, lambda_calc.LambdaStrategy.NormalOrder, lambda_calc.LambdaRules.Beta
    )

    assert len(trace) == 1
    assert trace[0].rule == lambda_calc.LambdaRule.Beta and not trace[0].position
    assert lambda_calc.alpha_equivalent(trace[0].result, term.abs("z", y))
    assert not lambda_calc.alpha_equivalent(trace[0].result, term.abs("y", y))
    assert lambda_calc.as_church_numeral(lambda_calc.church_numeral(5)) == 5


def test_ski_bracket_abstraction_preserves_identity() -> None:
    term, ski = lambda_calc.LambdaTerm, lambda_calc.SkiTerm
    identity = term.abs("x", term.var("x"))
    argument = ski.var("free")

    translated = lambda_calc.to_ski(identity)

    assert lambda_calc.normalize_ski(ski.app(translated, argument)) == argument
    assert lambda_calc.alpha_equivalent(lambda_calc.from_ski(translated), identity)


def test_hindley_milner_generalizes_let_bound_identity() -> None:
    expr = lambda_calc.HmExpr
    identity = expr.lambda_("x", expr.var("x"))
    use_as_bool = expr.apply(expr.var("id"), expr.boolean(True))
    use_as_int = expr.apply(expr.var("id"), expr.integer(42))
    program = expr.let("id", identity, expr.if_(use_as_bool, use_as_int, expr.integer(0)))

    result = lambda_calc.infer_hm(program)

    assert result.scheme.ty == lambda_calc.HmType.INT and not result.scheme.quantified
    assert (
        sum(c.reason == lambda_calc.ConstraintReason.Application for c in result.constraints) == 2
    )
    scheme = lambda_calc.infer_hm(identity).scheme
    assert len(scheme.quantified) == 1 and scheme.ty.domain == scheme.ty.range


def test_stlc_checks_a_curry_howard_proof_of_product_commutation() -> None:
    ty, term = lambda_calc.StlcType, lambda_calc.StlcTerm
    a, b = ty.atom("A"), ty.atom("B")
    pair_type = ty.product(a, b)
    argument = term.var("p")
    proof = term.lambda_("p", pair_type, term.pair(term.second(argument), term.first(argument)))
    goal = ty.arrow(pair_type, ty.product(b, a))

    assert lambda_calc.stlc_type(proof) == goal
    lambda_calc.check_stlc(proof, None, goal)
    with pytest.raises(ValueError, match="requested type"):
        lambda_calc.check_stlc(proof, None, ty.arrow(pair_type, pair_type))
