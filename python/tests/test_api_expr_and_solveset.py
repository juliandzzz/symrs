"""Ergonomic expression relations and exact univariate solution sets."""

from fractions import Fraction
from operator import lt

import pytest
import symrs as sr
from symrs.formula import Eq, Ne, Relational, exists


def test_ordering_builds_relations_with_exact_and_reflected_operands():
    x = sr.S("x")
    assert (x < "2*x") == Relational(x, 2 * x, "<")
    assert (x <= 5) == Relational(x, 5, "<=")
    reflected = lt(0, x)
    assert reflected == Relational(x, 0, ">")
    assert (Fraction(3, 2) <= x) == Relational(x, Fraction(3, 2), ">=")
    assert (sr.Symbol("w_") > x) == Relational(sr.Symbol("w_"), x, ">")
    assert x.__lt__(object()) is NotImplemented  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="not supported"):
        _ = x < object()


def test_comparison_formulas_compose_and_solve():
    x, y = sr.S("x", "y")
    assert exists(x, Eq(x**2, 2) & (x > 0)).decide().is_true
    assert (Eq(x**2 + y**2, 1) & (x > 0) & (y >= 0)).solve().is_sat


def test_structural_equality_and_hash_are_unchanged():
    x, y = sr.S("x", "y")
    assert (x == y) is False
    assert (x != y) is True
    assert (x == sr.E("x")) is True
    mapping: dict[sr.Expr, int] = {x: 1}
    assert mapping[sr.E("x")] == 1
    assert len({x, sr.E("x"), y}) == 2


def test_expr_reports_and_can_remove_domain_conditions():
    x = sr.S("x")
    ratio = x / x
    assert ratio.conditions == ["nonzero(x)"]
    assert ratio.without_conditions() == 1
    assert ratio.without_conditions().conditions == []
    assert ratio.conditions == ["nonzero(x)"]


def test_solve_falls_back_to_real_transcendental_finite_and_empty_sets():
    x = sr.S("x")
    assert sr.solve(Eq(sr.exp(x), 1), "x") == [{x: sr.E(0)}]
    assert sr.solve(Eq(sr.cos(x), 2), x) == []
    with pytest.raises(ValueError, match="use solveset"):
        sr.solve(sr.sin(x), x)


def test_solveset_keeps_periodic_solutions_as_symbolic_sets():
    x = sr.S("x")
    result = sr.solveset(Eq(sr.sin(x), 0), x)
    assert isinstance(result, sr.SymbolicSet)
    assert result.contains(0) is True
    assert result.as_dict()["kind"] in ("image", "union")


def test_solveset_preserves_open_regions_closed_points_and_source_holes():
    x = sr.S("x")
    result = sr.solveset(x**2 - 1 < 0, x)
    assert result.as_dict()["kind"] == "interval"
    assert result.contains(0) is True
    assert result.contains(1) is False
    assert result.contains(Fraction(-3, 2)) is False
    assert sr.solveset(x**2 - 1 <= 0, x).contains(1) is True
    assert sr.solveset(Ne(x**2 - 1), x).contains(1) is False
    assert sr.solveset(x / x > 0, x).contains(0) is False


def test_solveset_handles_high_degree_real_algebraic_roots():
    x = sr.S("x")
    result = sr.solveset(Eq(x**5 + x - 1), x)
    assert result.as_dict()["kind"] == "finite"
    (root,) = result.as_dict()["elements"]
    assert isinstance(root, sr.RealRoot)
    assert result.contains(root) is True
    assert result.contains(1) is False
