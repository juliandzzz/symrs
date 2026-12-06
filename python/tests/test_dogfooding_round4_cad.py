"""Regressions for exact real-formula ergonomics in dogfooding round four."""

from __future__ import annotations

import pytest
import symrs as sr
from symrs.real_geometry import RealFormula


def test_rational_inequality_under_three_quantified_real_variables() -> None:
    lam, c, g = sr.symbols("lam", "c", "g")
    premise = (lam > c) & (c > g) & (g >= 0)
    bound = (lam - c) / (lam - g) ** 2 <= 1 / (4 * (c - g))

    assert sr.forall([lam, c, g], premise.implies(bound)).decide().is_true
    assert sr.forall((v for v in (lam, c, g)), sr.implies(premise, bound)).decide().is_true


def test_iterable_binders_existing_names_and_symbols() -> None:
    x, y = sr.symbols("x", "y")

    assert sr.exists(iter(("x", y)), sr.Eq(x + y, 2) & (x > 0) & (y > 0)).decide().is_true
    assert sr.forall(["x", "y"], (x**2 + y**2) >= 0).decide().is_true


@pytest.mark.parametrize("quantifier", [sr.forall, sr.exists])
def test_empty_quantifier_variables_are_rejected(quantifier) -> None:
    with pytest.raises(ValueError, match="at least one variable"):
        quantifier(iter(()), sr.Eq(0))


@pytest.mark.parametrize(
    ("r", "within_domain", "outside_domain"),
    [
        pytest.param(sr.Symbol("r", positive=True), sr.Gt, sr.Le, id="positive"),
        pytest.param(sr.Symbol("r", nonnegative=True), sr.Ge, sr.Lt, id="nonnegative"),
        pytest.param(sr.Symbol("r", nonzero=True), sr.Ne, sr.Eq, id="nonzero"),
        pytest.param(sr.Symbol("r", negative=True), sr.Lt, sr.Ge, id="negative"),
        pytest.param(sr.Symbol("r", nonpositive=True), sr.Le, sr.Gt, id="nonpositive"),
    ],
)
def test_quantifiers_inherit_sign_assumptions(r, within_domain, outside_domain) -> None:
    plain = sr.Symbol("r")

    assert sr.forall(r, within_domain(plain)).decide().is_true
    assert sr.exists(r, outside_domain(plain)).decide().is_false
    assert sr.forall("r", ~outside_domain(r)).decide().is_true


def test_free_symbol_assumptions_are_outside_formula_negation() -> None:
    r = sr.Symbol("r", positive=True)

    lowered = (~(r < 2)).eliminate_quantifiers()

    assert lowered.free_variables == ["r"]
    assert lowered.evaluate({"r": 3})
    assert not lowered.evaluate({"r": 1})
    assert not lowered.evaluate({"r": -1})


def test_real_formula_constructors_use_the_same_assumptions() -> None:
    r = sr.Symbol("r", positive=True)

    assert RealFormula.forall(r, RealFormula.gt("r")).decide().is_true
    assert RealFormula.exists("r", RealFormula.le(r)).decide().is_false
    assert RealFormula.atom(r, ">=").evaluate({"r": 1})
    assert not RealFormula.atom(r, ">=").evaluate({"r": 0})


def test_inner_sign_domain_does_not_restrict_a_same_named_outer_variable() -> None:
    x = sr.Symbol("x")
    positive_x = sr.Symbol("x", positive=True)

    inner = sr.exists(positive_x, sr.sqrt(positive_x) > 0)

    assert sr.forall(x, inner).decide().is_true
    assert sr.forall(x, inner & (x > 0)).decide().is_false


def test_rational_relations_preserve_signs_and_removable_poles() -> None:
    x = sr.Symbol("x")
    reciprocal = (1 / x < 0).eliminate_quantifiers()
    negative = (~(1 / x < 0)).eliminate_quantifiers()
    equality = sr.Eq((x**2 - 1) / (x - 1), x + 1).eliminate_quantifiers()
    inequality = sr.Ne((x + 1) / x, 1).eliminate_quantifiers()

    assert reciprocal.evaluate({"x": -1})
    assert not reciprocal.evaluate({"x": 1})
    assert not reciprocal.evaluate({"x": 0})
    assert negative.evaluate({"x": 0})
    assert equality.evaluate({"x": -1})
    assert not equality.evaluate({"x": 1})
    assert inequality.evaluate({"x": -1})
    assert inequality.evaluate({"x": 1})
    assert not inequality.evaluate({"x": 0})


def test_square_root_bound_and_counterexample() -> None:
    lam = sr.Symbol("lam")
    bound = sr.sqrt(lam) <= lam

    assert sr.forall(lam, sr.implies(lam >= 1, bound)).decide().is_true
    assert sr.forall(lam, sr.implies(lam >= 0, bound)).decide().is_false
    assert not bound.eliminate_quantifiers().evaluate({"lam": sr.Q(1, 4)})


def test_nested_square_roots_use_fresh_bound_names_and_include_zero() -> None:
    x, occupied = sr.symbols("x", "_rad_0")
    nested = sr.sqrt(sr.sqrt(x))
    bound = sr.Eq(nested + x ** sr.Q(1, 2), occupied).eliminate_quantifiers()

    assert bound.free_variables == ["_rad_0", "x"]
    assert bound.evaluate({"x": 0, "_rad_0": 0})
    assert bound.evaluate({"x": 16, "_rad_0": 6})
    assert not bound.evaluate({"x": 16, "_rad_0": 2})
    assert not bound.evaluate({"x": -1, "_rad_0": 0})


def test_closed_rational_relations_have_exact_python_truth_values() -> None:
    lhs, rhs = sr.Q(1017, 1600), sr.Q(2, 3)

    assert bool(lhs <= rhs)
    assert bool(lhs < rhs)
    assert bool(rhs > lhs)
    assert bool(rhs >= lhs)
    assert not bool(rhs < lhs)
    assert bool(sr.Ne(lhs, rhs))
    assert not bool(sr.Eq(lhs, rhs))
    assert bool(sr.Eq(lhs, sr.Q(2034, 3200)))


def test_closed_algebraic_relations_fall_back_to_exact_cad() -> None:
    root = sr.sqrt(2)

    assert bool(root < sr.Q(3, 2))
    assert not bool(root < sr.Q(4, 3))
    assert bool(sr.Eq(root**2, 2))
    with pytest.raises(TypeError, match="closed comparison"):
        bool(sr.pi < 4)


def test_open_relations_still_have_no_python_truth_value() -> None:
    x = sr.Symbol("x")

    with pytest.raises(TypeError, match="a symbolic formula has no truth value"):
        bool(x > 0)


def test_real_decision_prints_boolean_and_exact_evidence() -> None:
    yes = sr.Eq(2, 2).decide()
    no = sr.Eq(2, 3).decide()
    witness = sr.exists("x", sr.Eq("x^2", 2)).decide()
    counterexample = sr.forall("x", sr.Eq("x^2", 2)).decide()

    assert str(yes) == repr(yes) == "RealDecision(True)"
    assert str(no) == repr(no) == "RealDecision(False)"
    assert str(witness) == repr(witness)
    assert repr(witness).startswith('RealDecision(True, witness={"x": ')
    assert str(counterexample) == repr(counterexample)
    assert repr(counterexample).startswith('RealDecision(False, counterexample={"x": ')
