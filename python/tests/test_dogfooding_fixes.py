"""Regression tests for real-world symbolic derivation dogfooding findings."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
from functools import partial

import pytest
import symrs as sr
from symrs import (
    Eq,
    S,
    diff,
    simplify,
    solve,
    solveset,
    sqrt,
    symbols,
    together,
)
from symrs.real_geometry import cad, decide_real_sentence, eliminate_quantifiers, exists, forall


def test_fractional_powers_combine_in_simplify_and_together() -> None:
    x, D = symbols("x D", positive=True)
    d2 = diff(D**2 * (1 - sqrt(1 - x**2 / D**2)), x, 2)
    expected = (1 - D**-2 * x**2) ** Fraction(-3, 2)
    for fn in (simplify, partial(simplify, full=True), together):
        assert fn(d2).without_conditions() == expected.without_conditions()

    a, b, z = symbols("a b z", positive=True)
    dz = diff((a**2 + z) / sqrt(2 * z + a**2 + b**2), z)
    expected = (z + b**2) * (2 * z + a**2 + b**2) ** Fraction(-3, 2)
    for fn in (simplify, partial(simplify, full=True), together):
        assert fn(dz).without_conditions() == expected.without_conditions()


@pytest.mark.parametrize("degree", [2, 4, 8])
def test_cancel_reduces_products_in_one_quadratic_extension(degree: int) -> None:
    x, y = symbols("x y")
    a = 1 + x / y**2
    root = sqrt(a)
    source = ((1 - root) * (1 + root)) ** degree - (1 - a) ** degree
    reduced = source.cancel()
    assert reduced.is_zero()
    assert set(source.conditions) <= set(reduced.conditions)
    # Multiplication by the conjugate would spuriously exclude x=0.
    assert (1 / (1 + root)).cancel().subs({x: 0, y: 1}).without_conditions() == Fraction(1, 2)


def test_cancel_symbolic_root_neither_divides_by_zero_nor_switches_branch() -> None:
    x, y = symbols("x y")
    # Solving S^2 = 1 + x*y for y without guarding x would replace this
    # by x/(S-1), which is undefined at x=0 on the positive branch.
    value = ((1 + sqrt(1 + x * y)) / y).cancel()
    assert value.subs({x: 0, y: 1}).without_conditions() == 2
    # No affine parameter exists for 1+x^2. Squares exposed by multiplying
    # out a sum must still reduce in the quadratic extension.
    s = sqrt(1 + x**2)
    assert ((1 - s) * (1 + s) + x**2).cancel().is_zero()


def test_solve_and_solveset_handle_parametric_and_concrete_radical_equations() -> None:
    x_free = S("x")
    x, D = symbols("x D", positive=True)
    lam, alpha, s = symbols("lam alpha s")
    eq_free = Eq((lam / alpha) * x_free / sqrt(1 - x_free**2 / D**2), s)
    eq = Eq((lam / alpha) * x / sqrt(1 - x**2 / D**2), s)

    assert len(solve(eq_free, x_free)) == 2
    roots = solve(eq, x)
    assert len(roots) == 1
    solution_set = solveset(eq, x).as_dict()
    assert solution_set["kind"] == "finite"
    assert len(solution_set["elements"]) == 2

    Dp, lp, ap, sp = symbols("D lam alpha s", positive=True)
    pos_roots = solve(Eq((lp / ap) * x / sqrt(1 - x**2 / Dp**2), sp), x)
    assert len(pos_roots) == 1

    y = sr.Symbol("y")
    assert solve(sqrt(y + 1) - 2, y) == [{y: 3}]
    assert solve(sqrt(y + 1) + 1, y) == []
    assert solve(sqrt(y) + sqrt(y + 3) - 3, y) == [{y: 1}]
    assert solve(sqrt(y) + sqrt(y + 3) - 1, y) == []
    assert solveset(sqrt(y + 1) - 2, y).as_dict()["kind"] == "finite"
    assert solveset(sqrt(y + 1) + 1, y).as_dict()["kind"] == "empty"


def test_cad_decides_three_var_radical_squared_inequality_and_accepts_limits() -> None:
    w, t, q = symbols("w t q")
    formula = forall(
        w,
        forall(
            t,
            forall(
                q,
                (
                    ~(
                        (w >= 1)
                        & (t >= 0)
                        & (t <= 1)
                        & (q >= 0)
                        & Eq(w**2 * q**2, 1 + (1 - t**2) * (w**2 - 1))
                    )
                )
                | (2 * (w**2 - t * (w**2 - 1) - w * q) <= w**2 * (w**2 - 1) * (1 - t) ** 2),
            ),
        ),
    )
    assert formula.decide().is_true
    assert decide_real_sentence(formula, max_sylvester_dimension=32, max_cells=50_000).is_true
    qf = eliminate_quantifiers(exists(t, Eq(t**2, sr.Symbol("c"))), max_sylvester_dimension=32)
    assert qf.evaluate({"c": 4}) and not qf.evaluate({"c": -1})
    tree = cad(["x^2 - 2"], ["x"], max_sylvester_dimension=32)
    assert len(tree.cells_at(1)) == 5


@pytest.mark.parametrize("assume_r_positive", [False, True])
def test_subs_matches_assumed_symbol_in_a_guarded_exponent(assume_r_positive: bool) -> None:
    g = sr.Symbol("g", positive=True)
    r = sr.Symbol("r", positive=True) if assume_r_positive else sr.Symbol("r")
    base = sqrt(1 + r) - 1

    substituted = (base ** (1 + g)).subs({g: 1})

    assert substituted.without_conditions() == (base**2).without_conditions()
    assert substituted.free_symbols() == [sr.Symbol("r")]
    if assume_r_positive:
        assert substituted.conditions == ["positive(r)"]
    else:
        assert any("real_power_domain" in guard for guard in substituted.conditions)


def test_subs_rejects_conflicting_spellings_of_the_same_symbol() -> None:
    x = sr.Symbol("x", positive=True)
    replacements: dict[sr.Expr | str, int] = {x: 1, "x": 2}
    with pytest.raises(ValueError, match="conflicting substitutions for"):
        (x + 1).subs(replacements)


def test_series_expands_fractional_power_of_a_vanishing_base() -> None:
    r = sr.Symbol("r")
    expression = (sqrt(1 + r) - 1) ** sr.rational(3, 2)
    exponent = Fraction(3, 2)
    expected = (
        sr.rational(1, 2) ** exponent
        * r**exponent
        * (1 - 3 * r / 8 + 27 * r**2 / 128 - 143 * r**3 / 1024)
    )

    result = sr.series(expression, r, 0, 5)

    assert result.expand().without_conditions().equals(expected.expand().without_conditions())
    at_point = result.subs({r: sr.rational(1, 100)}).without_conditions()
    reference = (Decimal("1.01").sqrt() - 1) ** Decimal("1.5")
    assert float(sr.to_sympy(at_point).evalf(40)) == pytest.approx(
        float(reference), abs=5e-13, rel=0
    )


def test_definite_integral_preserves_assumptions_on_symbolic_bound() -> None:
    a, t = S("a", "t")
    upper = sr.Symbol("U", positive=True)

    result = sr.integrate(a * t ** (-a), (t, 1, upper))

    assert "positive(U)" in result.conditions
    assert result.subs({a: 2, upper: 3}).without_conditions() == sr.rational(4, 3)


def test_definite_integral_preserves_pole_on_reciprocal_bound() -> None:
    t, u = S("t", "u")

    result = sr.integrate(t, (t, 0, 1 / u))

    assert "nonzero(u)" in result.conditions
    assert result.without_conditions() == (sr.rational(1, 2) * u**-2).without_conditions()


def test_definite_integral_preserves_parameter_guard_on_pi_bound() -> None:
    t, u = S("t", "u")
    result = sr.integrate(sr.sin(t), t, 0, sr.pi * (u / u))

    assert "nonzero(u)" in result.conditions
    assert result.without_conditions() == (sr.cos(0) - sr.cos(sr.pi)).simplify()


def test_definite_integral_checks_dummy_assumption_on_the_interval() -> None:
    t = sr.Symbol("t", positive=True)
    with pytest.raises(NotImplementedError, match="domain"):
        sr.integrate(t, (t, -1, 1))


def test_improper_integrate_uses_parametric_power_tail_limit() -> None:
    a, t, upper = sr.symbols("a", "t", "U", positive=True)

    result = sr.integrate(a * t ** (-a - 1), (t, upper, sr.oo))

    expected = upper ** (-a)
    assert result.without_conditions() == expected.without_conditions()
    assert result.conditions == expected.conditions


def test_improper_integrate_subtracts_signed_infinite_endpoints() -> None:
    t = sr.Symbol("t")
    assert sr.integrate(sr.exp(-t), (t, 0, sr.oo)) == 1
    assert sr.integrate(sr.exp(t), (t, -sr.oo, 0)) == 1
    assert sr.integrate(1 / (1 + t**2), (t, -sr.oo, sr.oo)) == sr.pi


@pytest.mark.parametrize(
    ("exponent", "lower", "message"),
    [(0, 1, "diverges"), (-1, 1, "diverges"), (-2, -1, "interior pole")],
)
def test_improper_integrate_rejects_proved_divergence(
    exponent: int, lower: int, message: str
) -> None:
    t = sr.Symbol("t")
    integrand = t**exponent if exponent else 1
    with pytest.raises(ValueError, match=message):
        sr.integrate(integrand, (t, lower, sr.oo))


def test_solve_rational_stationary_equation_retains_parameter_domain() -> None:
    w, rho = S("w", "rho")
    solutions = solve(diff(w + rho / w, w), w)

    assert len(solutions) == 2
    roots = []
    for solution in solutions:
        root = solution[w]
        assert isinstance(root, sr.Expr)
        assert any(condition.startswith("nonzero(") for condition in root.conditions)
        roots.append(float(sr.to_sympy(root.subs({rho: 4}).without_conditions()).evalf(40)))
    assert sorted(roots) == [-2, 2]


def test_solve_rational_equation_filters_a_cancelled_pole() -> None:
    x = sr.Symbol("x")
    assert solve((x**2 - 1) / (x - 1), x) == [{x: -1}]
    assert solve((x - 1) ** 2 / (x - 1), x) == []


def test_solve_rational_system_filters_poles_in_multiple_variables() -> None:
    x, y = S("x", "y")
    equations = [(x**2 - 1) / (y - 1), x - y]
    assert solve(equations, [x, y]) == [{x: -1, y: -1}]


def test_series_expands_fractional_powers_in_compositions() -> None:
    r, a, b = symbols("r a b")
    half, three_halves = Fraction(1, 2), Fraction(3, 2)
    cases = [
        (1 + r**three_halves, 0, 4, 1 + r**three_halves),
        (r**three_halves, 0, 4, r**three_halves),
        (a * r**three_halves + b * r**2, 0, 4, a * r**three_halves + b * r**2),
        (r**half / (1 - r), 0, 2, r**half + r**three_halves),
        (sr.exp(r**half), 0, 2, 1 + r**half + r / 2 + r**three_halves / 6 + r**2 / 24),
        (sqrt(1 + r) * r**three_halves, 0, 3, r**three_halves + r**Fraction(5, 2) / 2),
        (1 + (r - 1)**three_halves, 1, 4, 1 + (r - 1)**three_halves),
    ]
    for source, point, order, expected in cases:
        result = sr.series(source, r, point, order)
        assert result.without_conditions() == expected.without_conditions()
        has_rat_pow_domain = any(
            other.startswith("symrs::math::real_rational_power_domain(")
            for other in result.conditions
        )
        expected_conditions = {
            cond
            for cond in source.conditions
            if not (
                has_rat_pow_domain
                and (
                    cond.startswith("symrs::math::real_nonnegative(")
                    or cond.startswith("symrs::math::real_rational_power_domain(")
                )
            )
        }
        assert expected_conditions <= set(result.conditions)
        if any(
            cond.startswith("symrs::math::real_rational_power_domain(")
            for cond in source.conditions
        ):
            assert has_rat_pow_domain


@pytest.mark.parametrize("positive", [False, True])
def test_definite_integral_accepts_reciprocal_radical_bound(positive: bool) -> None:
    x = sr.Symbol("x")
    u = sr.Symbol("u", positive=True) if positive else sr.Symbol("u")
    upper = 1 / sqrt(u)

    polynomial = sr.integrate(x**2, (x, 0, upper))
    arctangent = sr.integrate(1 / (1 + x**2), (x, 0, upper))
    radical = sr.integrate(sqrt(x), (x, 0, upper))

    assert any(guard.endswith("positive(u)") for guard in polynomial.conditions)
    assert polynomial.subs({u: 16}).without_conditions() == sr.rational(1, 192)
    assert arctangent.subs({u: 16}).without_conditions() == sr.atan(sr.rational(1, 4))
    assert radical.subs({u: 16}).without_conditions() == sr.rational(1, 12)


def test_definite_integral_rejects_nonreal_radical_bound() -> None:
    x = sr.Symbol("x")
    for upper in (sr.I, sr.E("sqrt(-1)")):
        with pytest.raises(NotImplementedError, match="exact real bounds"):
            sr.integrate(x, (x, 0, upper))


def test_to_float_evaluates_exact_rational_powers_and_real_odd_roots() -> None:
    cases = (
        (sr.E("real_power(2, 3/2)"), 2**1.5),
        (sr.E(2) ** Fraction(3, 2), 2**1.5),
        (sr.E("real_power(-8, 1/3)"), -2.0),
        (sr.E("real_power(-8, 2/3)"), 4.0),
        (sr.E("real_power(0, 3/2)"), 0.0),
    )
    for expression, expected in cases:
        value = sr.Float(expression)
        assert isinstance(value, sr.Float)
        assert float(value) == pytest.approx(expected)

    with pytest.raises(ValueError, match="negative base"):
        sr.Float(sr.E("real_power(-8, 1/2)"))
    with pytest.raises(ValueError, match="zero"):
        sr.Float(sr.E("real_power(0, -1/2)"))


def test_native_and_interpreted_evaluators_agree_on_rational_power_branches() -> None:
    x, p = symbols("x p")
    evaluator = sr.Evaluator(
        [sr.E("real_power(x, 1/3)"), x**Fraction(2, 3), sr.E("real_power(4, p)")],
        [x, p],
    )
    compiled = evaluator.native_compile()
    points = [[-8.0, 1.5], [0.0, 0.5]]
    for actual in (evaluator.evaluate(points), compiled.evaluate(points)):
        assert list(actual[0]) == pytest.approx([-2.0, 4.0, 8.0])
        assert list(actual[1]) == pytest.approx([0.0, 0.0, 2.0])


def test_principal_power_uses_complex_branch_in_scalar_and_native_evaluators() -> None:
    value = sr.ComplexFloat(sr.E("principal_power(-8, 1/3)"))
    expected = complex(-8, 0)**(1 / 3)
    assert isinstance(value, sr.ComplexFloat)
    assert complex(value) == pytest.approx(expected)

    x = sr.Symbol("x")
    for expression in (sr.E("principal_power(x, 1/3)"), x**Fraction(1, 3)):
        evaluator = expression.evaluator([x])
        native = evaluator.native_compile(mode="complex")
        assert evaluator.evaluate([[-8.0]], mode="complex")[0][0] == pytest.approx(expected)
        assert native.evaluate([[-8.0]])[0][0] == pytest.approx(expected)
