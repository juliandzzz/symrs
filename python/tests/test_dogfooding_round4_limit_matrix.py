"""Regressions for parametric limits, rational matrices, and symbolic sets."""

from __future__ import annotations

import pytest
import symrs as sr


def test_limit_cancels_variable_independent_factors() -> None:
    rank, c, a = sr.symbols("rank", "c", "a")
    numerator = rank * c**2 / a**2
    denominator = rank / a**2

    result = sr.limit(numerator / denominator, c, 0)
    assert result.without_conditions() == 0
    assert result.conditions


@pytest.mark.parametrize("positive", [False, True])
def test_inverse_power_limit_allows_arbitrary_finite_parameter(positive: bool) -> None:
    c = sr.Symbol("c", positive=True) if positive else sr.Symbol("c")
    ell = sr.Symbol("ell")

    assert sr.limit(c / ell, ell, sr.oo).without_conditions() == 0
    assert sr.limit((c * ell) / (2 * ell), ell, sr.oo).without_conditions() == (c / 2).without_conditions()


def test_ratio_limit_uses_symbolic_leading_coefficients() -> None:
    x, a, b, d = sr.symbols("x", "a", "b", "d")
    c = sr.Symbol("c", nonzero=True)

    assert sr.limit((a * x**2 + b * x) / (c * x**2 + d), x, sr.oo).without_conditions() == (a / c).without_conditions()


def test_limit_at_a_symbolic_point() -> None:
    x, a = sr.symbols("x", "a")

    assert sr.limit((x**2 - a**2) / (x - a), x, a) == 2 * a


def test_limit_keeps_symbolic_coefficient_of_sine() -> None:
    x, c = sr.symbols("x", "c")

    assert sr.limit(c * sr.sin(x) / x, x, 0) == c


def test_exponential_limit_requires_a_known_sign() -> None:
    x = sr.Symbol("x")
    a = sr.Symbol("a")
    pos = sr.Symbol("pos", positive=True)
    neg = sr.Symbol("neg", negative=True)

    with pytest.raises(ValueError, match="limit is undetermined"):
        sr.limit(sr.exp(a * x), x, sr.oo)

    assert sr.limit(sr.exp(pos * x), x, sr.oo) == float("inf")
    assert sr.limit(sr.exp(neg * x), x, sr.oo) == 0


def test_determinant_of_rational_rank_one_matrix() -> None:
    t = sr.Symbol("t")
    q = 1 + t**2
    matrix = sr.Matrix([[1 / q, t / q], [t / q, t**2 / q]])

    assert matrix.det().without_conditions() == 0
    assert matrix.determinant().without_conditions() == 0
    assert matrix.rank() == 1


def test_determinant_preserves_domain_even_when_it_is_zero() -> None:
    x = sr.Symbol("x")
    diagonal = sr.Matrix.diag(1 / x, 2)
    singular = sr.Matrix([[1 / x, 1], [1, x]])

    assert diagonal.det() == 2 / x
    assert singular.det().without_conditions() == 0
    assert singular.det().eval_f64({"x": 1}) == 0
    with pytest.raises(ValueError, match="domain condition is false"):
        singular.det().eval_f64({"x": 0})


@pytest.mark.parametrize("full", [False, True])
def test_matrix_simplification_cancels_rational_entries(full: bool) -> None:
    x = sr.Symbol("x")
    matrix = sr.Matrix([[(x**2 - 1) / (x - 1) - x - 1]])

    assert matrix.simplify(full=full) == sr.Matrix.zeros(1)
    assert matrix.is_zero()
    assert not sr.Matrix([[x]]).is_zero()
    with pytest.raises(ValueError, match="domain condition is false"):
        matrix.simplify(full=full).trace().eval_f64({"x": 1})


def test_matrix_substitution_supports_mapping_and_single_symbol() -> None:
    x, y = sr.symbols("x", "y")
    matrix = sr.Matrix([[x, y], [x + y, x * y]])
    expected = sr.Matrix([[y, 2], [y + 2, 2 * y]])

    assert matrix.subs({x: y, y: 2}) == expected
    assert matrix.subs("x", 3) == sr.Matrix([[3, y], [3 + y, 3 * y]])
    assert sr.Matrix.zeros(0, 3).subs(x, 2).shape == (0, 3)


def test_matrix_equality_ignores_guards_but_trace_checks_them() -> None:
    x, y = sr.symbols("x", "y")
    r = 1 / x
    guarded_zero = r - r
    matrix = sr.Matrix([[guarded_zero]])

    assert sr.Matrix([[1]]) == sr.Matrix([[1 + r - r]])
    assert matrix == sr.Matrix.zeros(1)
    assert matrix != sr.Matrix.zeros(1, 2)
    assert matrix != object()
    with pytest.raises(ValueError, match="domain condition is false"):
        matrix.trace().eval_f64({"x": 0})
    with pytest.raises(ValueError, match="domain condition is false"):
        matrix.subs({x: y}).trace().eval_f64({"y": 0})


def test_symbolic_set_strings_are_meaningful() -> None:
    x = sr.Symbol("x")
    finite = sr.solve_transcendental(sr.exp(x) - 1, x)
    empty = sr.solve_transcendental(sr.cos(x) - 2, x)
    periodic = sr.solveset(sr.Eq(sr.sin(x), 0), x)
    interval = sr.solveset(x**2 - 1 < 0, x)

    assert str(finite) == "{0}"
    assert repr(finite) == "SymbolicSet({0})"
    assert str(empty) == "∅"
    assert "∈ \u2124" in str(periodic)
    assert str(interval).startswith("(")
    assert repr(interval) == f"SymbolicSet({interval})"
