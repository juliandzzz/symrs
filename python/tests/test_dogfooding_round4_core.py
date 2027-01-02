"""Round-four regressions for power branches, solving, and domain guards."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import pytest
from symrs import (
    E,
    Expr,
    Q,
    Reals,
    Symbol,
    diff,
    exp,
    log,
    logcombine,
    powdenest,
    simplify,
    solve,
    sqrt,
    symbols,
)


def test_second_derivative_matches_exact_fractional_power() -> None:
    x, D = symbols("x D", positive=True)
    phi = D**2 * (1 - sqrt(1 - x**2 / D**2))
    ddphi = simplify(diff(phi, x, 2), full=True)
    expected = (1 - D ** (-2) * x**2) ** (-Q(3, 2))

    assert simplify(ddphi - expected, full=True).is_zero()
    nonzero_radicands = [guard for guard in ddphi.conditions if guard.startswith("nonzero(1 -")]
    assert len(nonzero_radicands) <= 1


@pytest.mark.parametrize("rewrite", [simplify, partial(simplify, full=True), powdenest])
def test_power_transforms_merge_same_base_and_denest_symbolic_exponents(
    rewrite: Callable[[Expr], Expr],
) -> None:
    u, a = symbols("u", "a")
    t = Symbol("t")
    v = Symbol("v", positive=True)

    assert rewrite(u * u ** (a - 1) - u**a).is_zero()
    assert rewrite(u ** (-a) * u**a - 1).is_zero()
    assert rewrite(v * (1 / v) ** (1 - a) - v**a).is_zero()
    assert rewrite((t**2) ** (-a) - (t ** (-a)) ** 2).is_zero()


@pytest.mark.parametrize("head", ["real_power", "principal_power"])
def test_positive_power_branches_extract_integral_factors(head: str) -> None:
    M, rho = symbols("M rho", positive=True)
    value = E(f"{head}(rho * M^2 / 2, 1/2)")
    expected = M * sqrt(rho / 2)

    assert simplify(value - expected).is_zero()
    assert simplify(value - expected, full=True).is_zero()
    assert powdenest(value - expected).is_zero()


def test_rational_stationary_point_keeps_positive_symbol_key() -> None:
    w, M, rho = symbols("w M rho", positive=True)
    solutions = solve(diff(w / (4 * M) + M * rho / (8 * w), w), w)

    assert len(solutions) == 1
    row = solutions[0]
    assert next(iter(row)) is w
    assert w in row
    value = row[w]
    assert isinstance(value, Expr)
    assert simplify(value - M * sqrt(rho / 2), full=True).is_zero()


def test_other_solve_paths_use_caller_key_and_reject_negative_values() -> None:
    x = Symbol("x", positive=True)
    assert next(iter(solve(E("x^2 - 4"), [x])[0])) is x
    assert solve(E("x^2 - 4"), x, domain=Reals) == [{x: 2}]
    assert solve(E("x^2 + 1"), x) == []
    assert next(iter(solve(sqrt(x + 1) - 2, x)[0])) is x
    assert solve(exp(-x) - exp(1), x) == []
    assert next(iter(solve(exp(x) - exp(1), x)[0])) is x


def test_subs_discharges_true_constants_but_keeps_violated_guards() -> None:
    r = Symbol("r", positive=True)
    substituted = (r + 1).subs({r: 2})
    assert substituted == E(3)
    assert substituted.conditions == []
    assert (r + 1).subs({r: -2}).conditions

    x = Symbol("x")
    assert (x / x + sqrt(x)).subs({x: 4}).conditions == []


def test_equality_and_hash_distinguish_conditions_without_mutating_them() -> None:
    r = Symbol("r", positive=True)
    r_same = Symbol("r", positive=True)
    assert r == r_same
    assert hash(r) == hash(r_same)
    assert r != r.without_conditions()
    keyed: dict[Expr, int] = {r: 7}
    assert keyed[r_same] == 7
    assert r.without_conditions() not in keyed
    assert r.conditions == ["positive(r)"]
    assert simplify(r / r + r).conditions == ["positive(r)"]
    result = simplify(sqrt(1 - r**2) ** 2 + r**2)
    assert result.without_conditions() == 1
    assert result != 1
    assert result.conditions


def test_log_transforms_fold_logarithm_of_one() -> None:
    u = Symbol("u", positive=True)
    source = log(1 / u) + log(u)

    assert logcombine(log(1)).is_zero()
    assert logcombine(source).is_zero()
    assert simplify(source).is_zero()
    assert simplify(source, full=True).is_zero()
