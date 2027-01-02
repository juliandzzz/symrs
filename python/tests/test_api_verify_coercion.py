from operator import and_, or_

import pytest
from symrs import verify as v
from symrs.formula import Eq, Ge
from symrs.real_geometry import Eq as RealEq
from symrs.real_geometry import Ge as RealGe
from symrs.real_geometry import exists


@pytest.mark.parametrize("eq", [v.Eq, RealEq, Eq], ids=["smt", "real", "symbolic"])
def test_model_satisfaction_accepts_all_formula_types(eq):
    model = v.smt_solve(v.Eq("x", 2)).model
    assert model is not None
    assert model.satisfies(eq("x", 2))
    assert not model.satisfies(eq("x", 3))


@pytest.mark.parametrize("eq", [RealEq, Eq], ids=["real", "symbolic"])
@pytest.mark.parametrize(
    ("combine", "truth_at_zero_one_two"),
    [
        (and_, (False, False, False)),
        (or_, (True, True, False)),
        (v.SmtFormula.implies, (True, False, True)),
        (v.SmtFormula.iff, (False, False, True)),
    ],
    ids=["and", "or", "implies", "iff"],
)
def test_binary_smt_combinators_accept_mixed_formula_types(eq, combine, truth_at_zero_one_two):
    combined = combine(v.Eq("x", 1), eq("x", 0))
    assert isinstance(combined, v.SmtFormula)
    for value, expected in enumerate(truth_at_zero_one_two):
        model = v.smt_solve(v.Eq("x", value)).model
        assert model is not None
        assert model.satisfies(combined) is expected


def test_smt_all_and_any_coerce_each_operand():
    formulas = [v.Eq("x", 1), RealEq("x", 2), Eq("x", 3)]
    assert v.SmtFormula.all(formulas).solve().is_unsat
    union = v.SmtFormula.any(formulas)
    assert v.smt_solve_all([union, Eq("x", 2)]).is_sat
    assert v.smt_solve_all([union, Eq("x", 3)]).is_sat
    assert v.smt_solve_all([union, Eq("x", 4)]).is_unsat


def test_smt_all_enforces_the_aggregate_construction_budget():
    formula = v.SmtFormula.all([v.Eq("x")] * 1024)
    # 1024-conjunct formulas succeed under the 1M-node default budget.
    combined = v.SmtFormula.all([formula, RealEq("x"), formula])
    assert isinstance(combined, v.SmtFormula)
    doubled = v.SmtFormula.proposition("x")
    for _ in range(18):
        doubled = doubled & doubled
    with pytest.raises(ValueError, match="budget"):
        v.SmtFormula.all([doubled, RealEq("x"), doubled])


def test_if_else_accepts_symbolic_condition_and_computes_weakest_precondition():
    statement = v.Stmt.if_else(Eq("x"), v.Stmt.assign("y", 1), v.Stmt.assign("y", -1))

    pre = statement.weakest_precondition(RealEq("y", 1))

    assert (~pre.iff(v.Eq("x"))).solve().is_unsat


def test_while_accepts_mixed_formulas_and_proves_partial_correctness():
    invariant = Ge("x")
    loop = v.Stmt.while_loop(RealGe("x", 1), invariant, v.Stmt.assign("x", "x - 1"))
    post = v.Ge("x") & v.Lt("x", 1)

    assert {vc.kind for vc in loop.generate_vcs(invariant, post)} == {
        "loop_initialization",
        "loop_preservation",
        "loop_exit",
    }
    assert loop.verify(RealGe("x"), post).is_verified


def test_transition_methods_find_invariants_in_the_initial_ideal():
    transition = v.Transition(["x", "y"], [("x", "x + 1"), ("y", "y + 1")])
    initial = ["x - y"]
    expected = v.Eq("x - y")

    for basis in (
        transition.synthesize_invariants(initial, 1, mode="inductive"),
        transition.ideal_fixpoint(initial),
    ):
        (polynomial,) = basis
        assert (~expected.iff(v.Eq(polynomial))).solve().is_unsat


def test_transition_methods_accept_real_and_symbolic_ranking_domains():
    transition = v.Transition(["x"], [("x", "x - 1")])

    ranking = transition.synthesize_linear_ranking(RealGe("x", 1))

    assert ranking is not None
    assert transition.verify_ranking(Ge("x", 1), ranking).status == "verified"


def test_smt_coercion_rejects_quantified_real_formula():
    with pytest.raises(ValueError, match="quantifier"):
        v.SmtFormula.truth(True).implies(exists("x", RealEq("x")))


def test_smt_coercion_rejects_objects_without_a_conversion_protocol():
    with pytest.raises(TypeError, match=r"to_smt_formula()"):
        v.Stmt.skip().weakest_precondition(object())  # ty: ignore[invalid-argument-type]


def test_smt_coercion_rejects_invalid_conversion_results():
    class InvalidConverter:
        def to_smt_formula(self):
            return RealEq("x")

    with pytest.raises(TypeError, match="must return an SmtFormula"):
        v.SmtFormula.any([InvalidConverter()])


def test_smt_coercion_propagates_errors_from_conversion_method():
    class RaisingConverter:
        def to_smt_formula(self):
            raise AttributeError("conversion failed")

    with pytest.raises(AttributeError, match="conversion failed"):
        v.SmtFormula.truth(True) & RaisingConverter()


def test_smt_binary_operator_preserves_reflected_operation_fallback():
    class ReflectedOperand:
        def __rand__(self, _):
            return "reflected"

    assert v.SmtFormula.truth(True) & ReflectedOperand() == "reflected"
