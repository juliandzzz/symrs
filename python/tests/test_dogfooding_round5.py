"""Regression tests for Round 5 mathematical gaps and Python DX ergonomics."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time

import numpy as np
import pytest
import symrs as sr
from symrs import (
    And,
    Eq,
    Matrix,
    Max,
    Min,
    Not,
    Or,
    Q,
    Symbol,
    between,
    denom,
    diff,
    exists,
    expand_log,
    forall,
    fraction,
    iff,
    implies,
    integrate,
    limit,
    log,
    numer,
    oo,
    series,
    simplify_full,
    solve,
    sqrt,
    subs,
    symbols,
)


def test_p0_1_radical_together_constants_and_positive_factors() -> None:
    D, K, lam, alpha, s, y = symbols("D K lam alpha s y", positive=True)
    assert simplify_full(sqrt(D / (6 * K)) - sqrt(Q(1, 6) * D / K)).is_zero()
    assert simplify_full(
        sqrt(D**2 * lam**2 + alpha**2 * s**2)
        - D * lam * sqrt(1 + alpha**2 * s**2 / (D**2 * lam**2))
    ).is_zero()
    assert simplify_full(
        sqrt(1 - y**2 / (D**2 * (1 + y**2 / D**2))) - 1 / sqrt(1 + y**2 / D**2)
    ).is_zero()

    D0, bp2, cgam, rp, cp = symbols("D0 bp2 cgam rp cp", positive=True)
    assert simplify_full(
        sqrt(D0 * bp2 / (6 * K * cgam * rp * cp**2))
        - sqrt(Q(1, 6) * D0 * bp2 / (K * cgam * rp * cp**2))
    ).is_zero()
    assert simplify_full(
        sqrt(D0 * bp2 / (6 * K * cgam * rp * cp**2))
        - sqrt(D0 * bp2 / (6 * K * cgam * rp)) / cp
    ).is_zero()

    # Fenchel dual identity without auxiliary variable substitution
    x = Symbol("x", real=True)
    phi = D**2 * (1 - sqrt(1 - x**2 / D**2))
    x_star = y / sqrt(1 + y**2 / D**2)
    phi_star = D**2 * (sqrt(1 + y**2 / D**2) - 1)
    assert (y * x_star - phi.subs(x, x_star)).equals(phi_star)


def test_p0_2_real_power_merging_and_log_reciprocal_folding() -> None:
    t, a, u = symbols("t a u", positive=True)
    i_f = integrate(a * u * t ** (-a), (t, 1, 1 / u)) + integrate(a * t ** (-a - 1), (t, 1 / u, oo))
    assert simplify_full(i_f - (u**a - a * u) / (1 - a)).is_zero()
    assert simplify_full(u * log(1 / u) + u * log(u)).is_zero()
    assert simplify_full(log(1 / u)).equals(-log(u))
    assert expand_log(log(1 / u)).equals(-log(u))
    assert expand_log(log(u * a)).equals(log(u) + log(a))
    assert sr.logcombine(u * log(1 / u) + u * log(u)).is_zero()


def test_p1_3_cad_general_rational_powers() -> None:
    s, c = symbols("s c")
    dec1 = forall(
        [s, c],
        implies(And(s >= 0, c > 0), (1 + (s / c) ** 2) ** (-Q(3, 2)) <= 1),
    ).decide()
    assert dec1.is_true

    dec2 = forall(
        s,
        implies(And(s > 0, s < 1), (1 + 15 * s**4) ** Q(1, 4) < sqrt(1 + 3 * s**2)),
    ).decide()
    assert dec2.is_true

    x, D = symbols("x D")
    dec3 = forall(
        [x, D],
        implies(And(D > 0, x >= 0, x < D), (1 - x**2 / D**2) ** (-Q(3, 2)) >= 1),
    ).decide()
    assert dec3.is_true


def test_p1_4_cad_constant_sqrt_and_4var_single_sqrt_fast() -> None:
    a = Symbol("a")
    t0 = time.perf_counter()
    dec1 = forall(
        a,
        implies(
            And(a > 0, a <= Q(1, 2)),
            (3 * sqrt(3) / 2) * (1 + a) / sqrt((1 + a + a**2) ** 3) >= Q(5, 4),
        ),
    ).decide()
    assert dec1.is_true
    assert time.perf_counter() - t0 < 5.0

    d, g0, ep, eo = symbols("d g0 ep eo")
    t1 = time.perf_counter()
    dec2 = forall(
        [d, g0, ep, eo],
        implies(
            And(d >= 0, g0 >= 0, ep**2 + eo**2 <= d * ep),
            2 * (d * ep + g0 * eo) <= d**2 + sqrt(d**2 + g0**2) * d,
        ),
    ).decide()
    assert dec2.is_true
    assert time.perf_counter() - t1 < 10.0


def test_p2_5_matrix_scalar_div_is_zero_and_operations() -> None:
    t = Symbol("t")
    m = Matrix([[1, t], [t, t**2]])
    scaled = m / (1 + t**2)
    expected = (1 / (1 + t**2)) * m
    assert (scaled - expected).is_zero()

    zero_m = Matrix([[(t + 1) ** 2 - (t**2 + 2 * t + 1)]])
    assert zero_m.is_zero()

    # sum([M1, M2]) via 0 + M / M + 0
    m1 = Matrix([[1, 2], [3, 4]])
    m2 = Matrix([[5, 6], [7, 8]])
    assert sum([m1, m2]) == Matrix([[6, 8], [10, 12]])
    assert 0 + m1 == m1 and m1 + 0 == m1

    # NumPy integer and exact-integer float array construction
    assert Matrix(np.eye(2)) == Matrix.eye(2)
    assert Matrix(np.array([[1, 2], [3, 4]], dtype=np.int64)) == m1
    with pytest.raises(TypeError):
        Matrix(np.array([[0.5, 0.0], [0.0, 1.0]]))

    # Slicing, ones, applyfunc, expand, factor, cancel, together, simplify_full, norm, dot, subs
    assert m[:, 0] == Matrix([[1], [t]])
    assert m[0, :] == Matrix([[1, t]])
    assert m[0:2, 1:2] == Matrix([[t], [t**2]])
    assert Matrix.ones(2, 3) == Matrix([[1, 1, 1], [1, 1, 1]])
    assert Matrix.ones(2) == Matrix([[1, 1], [1, 1]])
    assert m1.applyfunc(lambda v: v * 2) == Matrix([[2, 4], [6, 8]])
    assert Matrix([[(t + 1) ** 2]]).expand() == Matrix([[t**2 + 2 * t + 1]])
    assert Matrix([[t**2 - 1]]).factor() == Matrix([[(t - 1) * (t + 1)]])
    assert Matrix([[(t**2 - 1) / (t - 1)]]).cancel().subs(t, 3) == Matrix([[4]])
    assert Matrix([[1 / t + 1 / (t + 1)]]).together().subs(t, 1) == Matrix([[Q(3, 2)]])
    p = Symbol("p", positive=True)
    assert Matrix([[sqrt(p**2)]]).simplify_full() == Matrix([[p]])
    assert Matrix([[3, 4]]).norm() == 5
    assert Matrix([[1, 2, 3]]).dot(Matrix([[4], [5], [6]])) == 32
    assert m.subs(t, 2) == Matrix([[1, 2], [2, 4]])
    assert m.subs(t=3) == Matrix([[1, 3], [3, 9]])


def test_p2_6_series_power_cancellation_and_condition_pruning() -> None:
    x, D = symbols("x D", positive=True)
    ser = series(D**2 * (1 - sqrt(1 - x**2 / D**2)), x, 0, 8)
    assert ser.conditions == []
    assert "(D^2)^-" not in str(ser)
    expected = x**2 / 2 + x**4 / (8 * D**2) + x**6 / (16 * D**4) + 5 * x**8 / (128 * D**6)
    assert ser.equals(expected)

    a, rank, c = symbols("a rank c", positive=True)
    lim = limit((rank * c**2 / a**2) / (rank / a**2), c, 0)
    assert lim == 0
    assert lim.conditions == []

    lam, alpha, s = symbols("lam alpha s", positive=True)
    dphi = diff(D**2 * (1 - sqrt(1 - x**2 / D**2)), x)
    sols = solve(Eq((lam / alpha) * dphi, s), x)
    assert len(sols) == 1
    assert len(sols[0][x].conditions) <= 4


def test_p2_7_rational_comparisons_and_formula_combinators() -> None:
    chained = 13 < Q(342, 25) < 14
    assert type(chained) is bool and chained is True
    and_val = True and (Q(1, 2) < Q(2, 3))
    assert type(and_val) is bool and and_val is True
    assert (Q(3, 2) > Q(5, 2)) is False
    assert (Q(1, 2) <= Q(1, 2)) is True

    x = Symbol("x")
    assert forall(x, iff(x > 0, -x < 0)).decide().is_true
    assert forall(x, implies(between(x, 0, 2), And(x >= 0, x <= 2))).decide().is_true
    assert forall(x, implies(between(x, 0, 2, closed=False), And(x > 0, x < 2))).decide().is_true
    assert forall(x, implies(And(x >= 0, True), Or(x > 0, Eq(x, 0)))).decide().is_true
    assert forall(x, Not(And(x > 1, x < 0))).decide().is_true
    assert And().decide().is_true
    assert Or().decide().is_false


def test_dx_expr_subs_diff_fraction_solve_and_python_protocols() -> None:
    x, y = symbols("x y")
    expr = x**2 * y**3
    assert expr.subs(x, 2) == 4 * y**3
    assert expr.subs(x=2, y=3) == 108
    assert subs(expr, x, 2) == 4 * y**3
    assert subs(expr, x=2, y=3) == 108

    assert diff(expr, x, y) == 6 * x * y**2
    assert diff(expr, x, 2, y, 1) == 6 * y**2
    assert expr.diff(x, y) == 6 * x * y**2
    assert expr.diff(x, 2, y, 2) == 12 * y

    # fraction / numer / denom / as_numer_denom including negative rational powers
    rat = 1 / x + 1 / y
    n, d = fraction(rat)
    assert (n, d) == rat.as_numer_denom()
    assert n.equals(x + y) and d.equals(x * y)
    assert numer(rat) == n and denom(rat) == d

    deriv = diff(1 / sqrt(1 + x**2), x)
    dn, dd = fraction(deriv)
    assert dn.equals(-x)
    assert dd.equals((1 + x**2) ** Q(3, 2))

    # solve(..., dict=False)
    assert solve(x**2 - 4, x, dict=False) == [-2, 2]
    assert solve([x + y - 3, x - y - 1], [x, y], dict=False) == [(2, 1)]

    # __abs__, __float__, numerator, denominator
    assert abs(Q(-3, 2)) == Q(3, 2)
    assert abs(x) == sr.abs(x)
    assert float(Q(1, 2)) == 0.5
    assert math.isclose(float(sqrt(2)), math.sqrt(2.0), rel_tol=1e-12)
    assert Q(7, 12).numerator == 7 and Q(7, 12).denominator == 12
    with pytest.raises(AttributeError):
        _ = x.numerator
    with pytest.raises(TypeError):
        float(x)


def test_dx_cad_abs_min_max_witness_counterexample_and_real_algebraic() -> None:
    x, y = symbols("x y")
    assert forall(x, abs(x) >= 0).decide().is_true
    assert forall(x, implies(abs(x) <= 2, x**2 <= 4)).decide().is_true
    assert forall([x, y], Min(x, y) <= Max(x, y)).decide().is_true
    assert forall([x, y], Eq(Min(x, y) + Max(x, y), x + y)).decide().is_true
    assert float(Min(Q(3, 2), Q(1, 2))) == 0.5
    assert float(Max(Q(3, 2), Q(1, 2))) == 1.5

    # RealDecision.witness & RealDecision.counterexample + RealAlgebraic repr/float
    sat_dec = exists(x, Eq(x**2, 2) & (x > 0)).decide()
    assert sat_dec.is_true
    assert sat_dec.witness is not None
    assert sat_dec.counterexample is None
    root = sat_dec.witness["x"]
    assert "RootOf(" in repr(root)
    assert "RootOf(" in str(root)
    assert math.isclose(root.to_float(), math.sqrt(2.0), rel_tol=1e-12)
    assert math.isclose(float(root), math.sqrt(2.0), rel_tol=1e-12)

    unsat_dec = forall(x, x**2 > 1).decide()
    assert unsat_dec.is_false
    assert unsat_dec.witness is None
    assert unsat_dec.counterexample is not None
    cex_val = float(unsat_dec.counterexample["x"])
    assert cex_val**2 <= 1.0 + 1e-12


def test_opt_in_tracing_emits_phase_diagnostics() -> None:
    env = os.environ.copy()
    env["SYMRS_LOG"] = "symrs::simplify=debug,symrs::real_geometry=debug"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import symrs as sr; D, K = sr.symbols('D K', positive=True); "
            "sr.simplify_full(sr.sqrt(D/(6*K)) - sr.sqrt(sr.Q(1,6)*D/K)); "
            "x = sr.Symbol('x'); sr.forall(x, x**2 >= 0).decide()",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "symrs::simplify" in proc.stderr
    assert "symrs::real_geometry" in proc.stderr

    with sr.trace_debug("symrs::simplify=debug"):
        x = Symbol("x", positive=True)
        assert simplify_full(sr.log(1 / x) + sr.log(x)).is_zero()
    sr.disable_tracing()
