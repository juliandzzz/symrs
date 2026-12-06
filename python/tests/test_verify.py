from fractions import Fraction

import pytest
from symrs import E, Expr
from symrs import verify as v
from symrs.real_geometry import Eq as RealEq
from symrs.real_geometry import Ge as RealGe
from symrs.real_geometry import exists


def test_smt_nonlinear_sat_returns_exact_certified_algebraic_witness():
    square_root = v.SmtFormula.compare("x**2", "==", 2) & v.SmtFormula.compare(E("x"), ">", 0)
    proposition = v.SmtFormula.proposition("enabled")
    result = v.smt_solve(square_root & proposition)

    assert result.is_sat and not result.is_unsat and not result.is_unknown
    assert result.status == "sat"
    assert result.model is not None and result.model.proposition("enabled") is True
    assert result.model.satisfies(square_root & proposition)
    value = result.model.real("x")
    assert value is not None and isinstance(value.polynomial, Expr)
    lower, upper = value.isolating_interval
    assert isinstance(lower, Fraction) and isinstance(upper, Fraction)
    assert lower < upper and upper > 0
    value.verify_certificate()


def test_smt_unsat_unknown_and_invalid_truth_coercion():
    formula = v.SmtFormula.compare("x**2", "<", 0)
    unsat = v.smt_solve(formula)
    assert unsat.status == "unsat" and unsat.model is None and unsat.reason is None
    assert unsat.is_unsat and not unsat.is_sat and not unsat.is_unknown
    unknown = v.smt_solve(v.SmtFormula.compare("x**2", "==", 2), max_theory_checks=0)
    assert unknown.status == "unknown" and unknown.model is None and unknown.reason
    assert unknown.is_unknown and not unknown.is_sat and not unknown.is_unsat
    with pytest.raises(TypeError, match="symbolic formulas"):
        bool(formula)


@pytest.mark.parametrize(
    ("constructor", "rhs", "inside", "outside"),
    [
        (v.Eq, Fraction(1, 2), Fraction(1, 2), 1),
        (v.Ne, 1, 0, 1),
        (v.Lt, 0, -1, 0),
        (v.Le, 1, 1, 2),
        (v.Gt, 0, 1, 0),
        (v.Ge, 1, 1, 0),
    ],
)
def test_smt_formula_binary_relations_use_exact_operands(constructor, rhs, inside, outside):
    assert constructor(lhs=E("x"), rhs=rhs).solve().is_sat
    assert constructor(lhs=inside, rhs=rhs).solve().is_sat
    assert constructor(lhs=outside, rhs=rhs).solve().is_unsat


class _SmtFormulaInput:
    def __init__(self, formula: v.SmtFormula) -> None:
        self.formula = formula

    def to_smt_formula(self) -> v.SmtFormula:
        return self.formula


def test_smt_solve_all_uses_one_model_and_budget():
    lower = v.Gt("x")
    upper = v.Le("x", Fraction(1, 2))
    result = v.smt_solve_all(formula for formula in (lower, _SmtFormulaInput(upper), RealGe("x")))
    assert result.is_sat and result.model is not None
    assert result.model.satisfies(lower) and result.model.satisfies(upper)

    assert v.smt_solve_all([lower, v.Le("x")]).is_unsat
    assert v.smt_solve_all([]).is_sat
    assert v.smt_solve_all([lower], max_theory_checks=0).is_unknown
    assert lower.solve(max_theory_checks=0).is_unknown


def test_smt_from_real_formula_rejects_quantifiers():
    assert v.SmtFormula.from_real_formula(RealEq("x^2", 2)).solve().is_sat
    with pytest.raises(ValueError, match="quantifier"):
        v.SmtFormula.from_real_formula(exists("x", RealEq("x^2", 2)))
    with pytest.raises(ValueError):
        v.Eq("sin(x)", "sin(x)")


def test_verification_wrappers_accept_real_and_convertible_formulas():
    pre = RealGe("x", 1)
    post = _SmtFormulaInput(v.Ge("x", 1))
    statement = v.Stmt.skip()
    assert v.smt_solve(pre).is_sat
    assert v.smt_solve(post).is_sat
    assert v.smt_solve(~v.weakest_precondition(statement, post).iff(v.Ge("x", 1))).is_unsat
    assert len(v.generate_vcs(pre, statement, post)) == 1
    assert v.verify_hoare_triple(pre, statement, post).is_verified

    transition = v.Transition(["x"], [("x", "x-1")])
    ranking = v.synthesize_linear_ranking(pre, transition)
    assert ranking is not None
    assert v.verify_ranking_function(post, transition, ranking).status == "verified"


def test_formula_construction_checks_recursive_size_before_copying():
    formula = v.SmtFormula.proposition("x")
    for _ in range(10):
        formula = formula & formula
    with pytest.raises(ValueError, match="budget"):
        formula & formula


def test_weakest_precondition_substitutes_assignments_in_program_order():
    statement = v.Stmt.sequence([v.Stmt.assign("x", "x+1"), v.Stmt.assign("y", "2*x")])
    wp = v.weakest_precondition(statement, v.SmtFormula.compare("y", ">=", 2))
    original = v.SmtFormula.compare("x", ">=", 0)
    assert v.smt_solve(~wp.iff(original)).status == "unsat"


def test_hoare_loop_proves_initialization_preservation_and_exit():
    invariant = v.SmtFormula.compare("x", ">=", 0)
    guard = v.SmtFormula.compare("x", ">=", 1)
    loop = v.Stmt.while_loop(guard, invariant, v.Stmt.assign("x", "x-1"))
    post = invariant & ~guard
    conditions = v.generate_vcs(invariant, loop, post)
    assert {condition.kind for condition in conditions} == {
        "loop_initialization",
        "loop_preservation",
        "loop_exit",
    }
    assert all(v.smt_solve(~condition.formula).status == "unsat" for condition in conditions)
    report = v.verify_hoare_triple(invariant, loop, post)
    assert report.is_verified and len(report.obligations) == 3
    assert all(result.status == "valid" for result in report.obligations)


def test_failed_hoare_obligation_returns_exact_countermodel():
    pre = v.SmtFormula.compare("x", "==", 0)
    post = v.SmtFormula.compare("x", "==", 2)
    stmt = v.Stmt.if_else(pre, v.Stmt.assign("x", 1), v.Stmt.assert_(post))
    report = v.verify_hoare_triple(pre, stmt, post)
    assert not report.is_verified
    (failure,) = report.obligations
    assert failure.status == "counterexample"
    assert failure.countermodel is not None
    assert failure.countermodel.satisfies(pre & ~failure.condition.formula)


def test_template_invariants_and_ideal_pullback_stabilization():
    transition = v.Transition(["x", "y"], [("x", "x+1"), ("y", "y+1")])
    initial = ["x-y"]
    expected = v.SmtFormula.compare("x-y", "==")
    for basis in (
        v.synthesize_invariants(initial, transition, 1),
        v.ideal_fixpoint(initial, transition),
    ):
        (polynomial,) = basis
        assert v.smt_solve(~expected.iff(v.SmtFormula.compare(polynomial, "=="))).status == "unsat"


def test_farkas_ranking_synthesis_and_failed_unit_decrease():
    domain = v.SmtFormula.compare("x", ">=", 1)
    descending = v.Transition(["x"], [("x", "x-1")])
    ranking = v.synthesize_linear_ranking(domain, descending)
    assert isinstance(ranking, Expr)
    assert v.verify_ranking_function(domain, descending, ranking).status == "verified"

    ascending = v.Transition(["x"], [("x", "x+1")])
    assert v.synthesize_linear_ranking(domain, ascending) is None
    failed = v.verify_ranking_function(domain, ascending, "x")
    assert failed.status == "counterexample" and failed.obligation == "unit_decrease"
    assert failed.model is not None and failed.model.satisfies(domain)
