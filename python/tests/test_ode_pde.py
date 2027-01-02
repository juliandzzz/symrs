"""Differential checks against SymPy for the exact first-order solver families."""

from fractions import Fraction

import pytest
import symrs as sr

sp = pytest.importorskip("sympy")


@pytest.mark.parametrize(
    ("family", "ic"),
    [
        ("affine", None),
        ("affine", (Fraction(1, 3), Fraction(7, 3))),
        ("constant_forcing", (2, 5)),
        ("euler", None),
        ("euler", (2, 3)),
    ],
)
def test_dsolve_matches_sympy(family, ic):
    x, y = sr.Symbol("x"), sr.Symbol("y")
    coefficient, remainder = {
        "affine": (1, 2 * y + 3),
        "constant_forcing": (1, Fraction(1, 2)),
        "euler": (x, 2 * y),
    }[family]
    solution = sr.dsolve(x, y, coefficient, remainder, ic=ic)

    sx = sp.Symbol("x")
    sy = sp.Function("y")(sx)
    equation = sp.Eq(
        sr.to_sympy(sr.Expr(coefficient)) * sy.diff(sx)
        + sr.to_sympy(sr.Expr(remainder)).subs(sp.Symbol("y"), sy),
        0,
    )
    ics = None if ic is None else {sy.subs(sx, ic[0]): ic[1]}
    oracle = sp.dsolve(equation, sy, ics=ics).rhs
    assert isinstance(solution, sr.OdeSolution)
    assert sp.simplify(sr.to_sympy(solution.expr) - oracle) == 0
    assert solution.verify()
    assert sr.to_sympy(solution.residual.without_conditions()) == 0
    assert solution.initial_condition == ic
    if family == "euler":
        assert solution.singular_points == [0]
        assert "x != 0" in solution.domain_conditions
    else:
        assert solution.singular_points == []
        assert solution.domain_conditions == []


def test_dsolve_coefficient_keywords_and_integration_constant():
    solution = sr.dsolve(x="x", y="y", deriv_coeff=1, remainder=0, constant="A")
    assert solution.expr == sr.Symbol("A")
    assert solution.verify()
    with pytest.raises(AttributeError):
        solution.expr = sr.Expr(1)  # ty: ignore[invalid-assignment]


def test_ode_reports_distinct_failures():
    x, y = sr.Symbol("x"), sr.Symbol("y")
    with pytest.raises(NotImplementedError, match="NonlinearEquation"):
        sr.dsolve(x, y, 1, y**2)
    with pytest.raises(ValueError, match="distinct"):
        sr.dsolve(x, x, 1, 0)
    with pytest.raises(ValueError, match="singular point"):
        sr.dsolve(x, y, x, 2 * y, ic=(0, 1))
    with pytest.raises(ValueError, match="exact unguarded rationals"):
        sr.dsolve(x, y, 1, y, ic=(x, 1))
    with pytest.raises(ValueError, match="tuple of length 2"):
        sr.dsolve(x, y, 1, y, ic=(0,))  # ty: ignore[invalid-argument-type]
    high_power = sr.dsolve(x, y, x, 129 * y)
    assert high_power.verify() and high_power.singular_points == [0]


@pytest.mark.parametrize(
    ("velocity", "reaction", "amplitude", "rate"),
    [(2, 3, 5, 7), (Fraction(-2, 3), Fraction(1, 2), Fraction(3, 5), -1)],
)
def test_transport_pde_matches_sympy_residual_and_profile(
    velocity, reaction, amplitude, rate
):
    x, t, u = (sr.Symbol(name) for name in ("x", "t", "u"))
    solution = sr.pdsolve(x, t, u, velocity, 1, reaction * u, amplitude, rate)
    assert solution.expr == sr.pdsolve(
        x=x, t=t, u=u, spatial_coeff=velocity, temporal_coeff=1, remainder=reaction * u,
        initial_amplitude=amplitude, spatial_rate=rate,
    ).expr

    sx, st = sp.symbols("x t")
    su = sp.Function("u")(sx, st)
    equation = sp.Eq(su.diff(st) + velocity * su.diff(sx) + reaction * su, 0)
    expr = sr.to_sympy(solution.expr)
    verified, _ = sp.checkpdesol(equation, sp.Eq(su, expr), func=su)
    assert verified
    assert isinstance(solution, sr.PdeSolution)
    assert sr.to_sympy(solution.residual) == 0
    time, profile = solution.initial_condition
    assert time == 0
    assert sr.to_sympy(profile) == amplitude * sp.exp(rate * sx)
    assert expr.subs(st, 0) == sr.to_sympy(profile)
    assert solution.domain_conditions == []
    assert solution.verify()


def test_transport_pde_reports_distinct_failures():
    x, t, u = (sr.Symbol(name) for name in ("x", "t", "u"))
    with pytest.raises(NotImplementedError, match="NonzeroForcing"):
        sr.pdsolve(x, t, u, 2, 1, u + 1, 5, 7)
    with pytest.raises(ValueError, match="distinct"):
        sr.pdsolve(x, x, u, 2, 1, u, 5, 7)
    with pytest.raises(ValueError, match="exact unguarded rationals"):
        sr.pdsolve(x, t, u, 2, 1, u, x, 7)
    with pytest.raises(OverflowError, match="RationalBits"):
        sr.pdsolve(x, t, u, 2, 1, u, 1 << 4096, 7)
