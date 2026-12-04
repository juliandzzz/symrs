"""Exact integer QE and propositional interpolation from verification formulas."""

from fractions import Fraction

import pytest
from symrs import logic
from symrs import verify as v


def test_decide_presburger_lia_distinguishes_integer_and_real_satisfiability() -> None:
    equation = v.Eq("2*x", 1)
    assert v.smt_solve(equation).is_sat
    assert not v.decide_presburger_lia(equation, [("exists", "x")])
    assert v.decide_presburger_lia(v.Eq("x", "y"), [("forall", "x"), ("exists", "y")])
    assert not v.decide_presburger_lia(v.Eq("x", "y"), [("exists", "y"), ("forall", "x")])


def test_eliminate_presburger_lia_composes_with_native_logic() -> None:
    qe = logic.qe
    even = v.eliminate_presburger_lia(v.Eq("a", "2*x"), [("exists", "x")])
    assert isinstance(even, qe.PresburgerFormula)
    parity = qe.PresburgerFormula.divides(2, qe.LinearTerm.variable("a"))
    assert qe.decide_presburger(qe.PresburgerFormula.forall("a", even.implies(parity)))
    assert qe.decide_presburger(qe.PresburgerFormula.forall("a", parity.implies(even)))


def test_check_integer_inductive_reports_obligations_separately() -> None:
    init, invariant = v.Eq("x", 1), v.Ne("x", 0)
    step = v.Transition(["x"], [("x", "2*x+1")])
    report = v.check_integer_inductive(step, init, invariant)
    assert isinstance(report, v.PresburgerInductiveReport)
    assert report.initiation and report.consecution and report.is_inductive()
    assert v.smt_solve(invariant & v.Eq("2*x+1", 0)).is_sat

    bad_step = v.Transition(["x"], [("x", "x-1")])
    report = v.check_integer_inductive(bad_step, init, invariant)
    assert report.initiation and not report.consecution and not report.is_inductive()


def test_craig_interpolant_smt_supports_implications_and_bmc_partitions() -> None:
    s0, s1, s2 = [v.SmtFormula.proposition(f"safe@{k}") for k in range(3)]
    left = s0 & s0.implies(s1)
    right = s1.implies(s2) & ~s2
    cut = v.craig_interpolant_smt(left, right, unsat_conjunction=True)
    assert v.smt_solve(~cut.iff(s1)).is_unsat
    assert v.smt_solve(left & ~cut).is_unsat
    assert v.smt_solve(cut & right).is_unsat

    atom = v.Eq("x", 0)
    cut = v.craig_interpolant_smt(s0 & atom, atom | s2)
    assert v.smt_solve(~cut.iff(atom)).is_unsat


def test_bridge_rejects_unsupported_inputs_and_exhausted_limits() -> None:
    with pytest.raises(ValueError, match="nonlinear"):
        v.decide_presburger_lia(v.Eq("x**2", 4), [("exists", "x")])
    with pytest.raises(ValueError, match="noninteger"):
        v.eliminate_presburger_lia(v.Eq("x", Fraction(1, 2)), [("exists", "x")])
    with pytest.raises(ValueError, match="free integer variable"):
        v.decide_presburger_lia(v.Eq("x", 0), [])
    with pytest.raises(ValueError, match="does not entail"):
        v.craig_interpolant_smt(v.Eq("x", 0), v.Ge("x", 0))
    with pytest.raises(ValueError, match="limit"):
        v.decide_presburger_lia(v.SmtFormula.truth(True), [], limits=logic.LogicLimits(max_nodes=0))
