"""Public entry points for the core Python API."""

from __future__ import annotations

from fractions import Fraction

import pytest
import symrs as sr
from symrs import algebra, calculus, core, formula, ode, pde, simplification, solvers
from symrs.real_geometry import RealFormula
from symrs.verify import SmtFormula


def test_verbs_are_exported_from_their_owning_modules() -> None:
    assert sr.atanh is sr.special.atanh
    assert "atanh" not in core.__all__
    assert sr.symbols is core.symbols
    assert sr.subs is core.subs
    assert sr.diff is calculus.diff
    assert sr.integrate is calculus.integrate
    assert sr.limit is calculus.limit
    assert sr.series is calculus.series
    assert sr.expand is algebra.expand
    assert sr.factor is algebra.factor
    assert sr.collect is algebra.collect
    assert sr.together is algebra.together
    assert sr.cancel is algebra.cancel
    assert sr.apart is algebra.apart
    assert sr.gcd is algebra.gcd
    assert sr.simplify is simplification.simplify
    assert sr.dsolve is ode.dsolve
    assert sr.pdsolve is pde.pdsolve
    assert sr.solve is solvers.solve
    assert sr.Eq is core.Eq is formula.Eq


@pytest.mark.parametrize("names", [("x y z",), ("x, y,z",), ("x", "y", "z")])
def test_symbols_split_names_and_pass_assumptions(names: tuple[str, ...]) -> None:
    x, y, z = sr.symbols(*names, positive=True)
    assert [symbol.name for symbol in (x, y, z)] == ["x", "y", "z"]
    assert all(symbol.is_positive() for symbol in (x, y, z))


def test_symbols_always_returns_tuple_and_s_returns_single_symbol() -> None:
    (x,) = sr.symbols("  x  ")
    assert isinstance(x, sr.Symbol)
    assert x.name == "x"
    assert sr.symbols("x") == (sr.S("x"),)
    with pytest.raises(ValueError, match="requires a name"):
        sr.symbols("   ")


def test_diff_and_is_zero_use_exact_expression_operations() -> None:
    x = sr.S("x")
    assert sr.diff("x^3", x, 2) == 6 * x
    assert sr.diff(3, x).is_zero()
    assert (x - x).is_zero()
    assert not x.is_zero()
    with pytest.raises(ValueError, match="at least one"):
        sr.diff(x, x, order=0)
    with pytest.raises(TypeError):
        sr.diff(x, x, order=1.5)  # ty: ignore[invalid-argument-type]


def test_integrate_indefinitely_or_over_an_interval() -> None:
    x = sr.S("x")
    assert sr.diff(sr.integrate("x^2", x), x) == x**2
    assert sr.integrate("x^2", (x, 0, 2)) == sr.E(Fraction(8, 3))
    assert sr.integrate("x^2", x, 0, 2) == sr.E(Fraction(8, 3))
    antideriv = sr.integrate(x**2 * sr.exp(x), x)
    assert sr.simplify(sr.diff(antideriv, x) - x**2 * sr.exp(x)) == 0


def test_integrate_returns_checked_steps_and_decisions_on_request() -> None:
    x = sr.S("x")
    primitive, overview, steps = x.integrate_with_steps(x)
    decision = sr.risch(x, x, special=True)
    assert isinstance(decision, sr.RischResult) and decision.status == "elementary"
    assert primitive == decision.antiderivative == x**2 / 2
    assert overview.steps == steps and steps


def test_integrate_rejects_mixed_bounds_and_indefinite_only_options() -> None:
    x = sr.S("x")
    with pytest.raises(TypeError, match="both lower and upper"):
        sr.integrate(x, x, 1)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="not both"):
        sr.integrate(x, (x, 0, 2), 0, 2)  # ty: ignore[no-matching-overload]
    with pytest.raises(TypeError):
        sr.integrate(x, (x, 0, 2), trace=True)  # ty: ignore[no-matching-overload]


def test_limit_and_series_delegate_at_the_requested_point() -> None:
    x = sr.S("x")
    assert sr.limit("sin(x)/x", x, 0) == 1
    assert sr.limit("x^2", x, "oo") == float("inf")
    assert sr.series("x^3", x, point=1, order=1) == 1 + 3 * (x - 1)
    expected = 1 + x + x**2 / 2 + x**3 / 6 + x**4 / 24 + x**5 / 120 + x**6 / 720
    assert sr.series("exp(x)", x) == expected


def test_algebra_verbs_coerce_exact_inputs() -> None:
    x, y = sr.S("x", "y")
    assert sr.expand("(x + 1)^2") == x**2 + 2 * x + 1
    assert sr.factor("x^2 - 1") == (x - 1) * (x + 1)
    assert sr.factor("x^2 - 2", x, extension=sr.sqrt(2)) == sr.E("x^2 - 2").factor(x, sr.sqrt(2))
    assert sr.collect("x*y + x + 1", x) == x * (y + 1) + 1
    assert sr.together("1/x + 1/y").without_conditions() == ((x + y) / (x * y)).without_conditions()
    assert sr.cancel("(x^2-1)/(x-1)").without_conditions() == x + 1
    assert sr.apart("1/(x*(x+1)^2)", x).without_conditions() == (x**-1 - (x + 1) ** -1 - (x + 1) ** -2).without_conditions()
    assert sr.gcd("x^2 - 1", "(x - 1)^2") == x - 1
    assert sr.subs("x + y", {x: "2*y", "y": Fraction(1, 2)}) == 2 * y + Fraction(1, 2)


@pytest.mark.parametrize("full", [False, True])
def test_simplify_propagates_assumptions(full: bool) -> None:
    x = sr.S("x")
    facts = sr.Assumptions()
    facts.positive(x)
    expr = sr.E("sqrt(x^2)")
    assert sr.simplify(expr, facts, full=full) == x
    assert expr.simplify(facts, full=full) == x
    assert sr.Matrix([[expr]]).simplify(facts, full=full) == sr.Matrix([[x]])


def test_solve_normalizes_equations_and_infers_variables() -> None:
    x, y = sr.S("x", "y")
    assert sr.solve(sr.Eq("x^2", 4)) == [{x: -2}, {x: 2}]
    assert sr.solve([sr.Eq(x + y, 4), x - y], [x, y]) == [{x: 2, y: 2}]
    assert sr.Expr.solve(equations=[sr.Eq(x + y, 4), x - y], vars=[x, y]) == [{x: 2, y: 2}]
    assert sr.Expr.solve(sr.Eq(x, 2), x) == [{x: 2}]
    assert sr.solve(sr.Eq(x**2, -1), x, domain=sr.Reals) == []


def test_dsolve_accepts_equality_in_the_ode_remainder() -> None:
    x, y = sr.S("x", "y")
    solution = sr.dsolve(x, y, 1, sr.Eq(3, 5), ic=(0, 0))
    assert solution.verify()
    assert solution.expr == 2 * x


@pytest.mark.parametrize(
    ("constructor", "operator"),
    [(sr.Eq, "=="), (sr.Ne, "!="), (sr.Lt, "<"), (sr.Le, "<="), (sr.Gt, ">"), (sr.Ge, ">=")],
)
def test_relations_are_exact_immutable_objects(constructor, operator: str) -> None:
    x = sr.S("x")
    relation = constructor("x^2")
    assert isinstance(relation, sr.Relational)
    assert relation.lhs == x**2 and relation.rhs.is_zero() and relation.op == operator
    with pytest.raises((AttributeError, TypeError)):
        relation.rhs = x
    with pytest.raises(TypeError):
        bool(relation)


def test_formula_boolean_connectives_and_quantifiers() -> None:
    x, a = sr.S("x", "a")
    assert sr.Eq(x, 1).as_expr() == x - 1
    positive = sr.Gt(x)
    tautology = positive.iff(~sr.Le(x)) & positive.implies(sr.Ge(x))
    assert sr.forall(x, tautology).decide().is_true
    eliminated = sr.exists(x, sr.Eq(x**2, a)).eliminate_quantifiers()
    assert eliminated.evaluate({a: Fraction(1, 3)})
    assert not eliminated.evaluate({a: Fraction(-1, 3)})
    with pytest.raises(ValueError, match="quantif"):
        sr.exists(x, sr.Eq(x)).to_smt_formula()


def test_formula_interoperates_with_native_real_and_smt_leaves() -> None:
    x = sr.S("x")
    positive = RealFormula.atom(x, ">")
    assert sr.exists(x, sr.Eq(x, 2) & positive).decide().is_true
    assert sr.forall(x, sr.Ge(x) | RealFormula.atom(x, "<")).decide().is_true
    assert sr.exists(x, positive).decide().is_true
    assert sr.exists(x, positive & sr.Eq(x, 2)).decide().is_true
    negative = SmtFormula.compare(x, "<", 0)
    assert (sr.Eq(x**2, 1) & negative).solve().status == "sat"
    assert (sr.Gt(x) & negative).solve().status == "unsat"
    assert (negative | sr.Gt(x)).solve().status == "sat"
    assert sr.Eq(x**2, 2).solve(max_theory_checks=0).status == "unknown"
    assert (sr.Eq(x**2, 1) & positive).solve().is_sat


def test_polynomial_degree_uses_the_inner_variable_order() -> None:
    polynomial = sr.polynomial("x^3 + y", ["y", "x"])
    assert polynomial.variables == ["y", "x"]
    assert polynomial.degree("x") == 3
    assert polynomial.degree("y") == 1
    assert polynomial.degree("z") is None
    assert sr.polynomial("x^2", ["x", "y"]).degree("y") == 0
    assert sr.polynomial("0", ["x"]).degree("x") is None


def test_groebner_respects_variable_precedence_and_monomial_order() -> None:
    x, y = sr.S("x", "y")
    generators = [x - y, y**2 - 1]
    assert sr.groebner(generators) == sr.groebner(generators, [x, y], order="lex")
    assert set(sr.groebner(generators, [y, x])) == {y - x, x**2 - 1}
    generators = [x * y - 1, y**2 - x]
    assert set(sr.groebner(generators, [x, y], order="grevlex")) == {
        x**2 - y,
        x * y - 1,
        y**2 - x,
    }
    assert set(sr.groebner(["x*y - 1", "y^2 - x"], ["x", "y"], order="grevlex")) == {
        x**2 - y,
        x * y - 1,
        y**2 - x,
    }
    with pytest.raises(ValueError, match="order"):
        sr.groebner(generators, order="unknown")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="duplicate declared variable"):
        sr.groebner(generators, [x, x])
    with pytest.raises(ValueError, match="outside the declared ring"):
        sr.groebner(generators, [x])


def test_integrated_pi_trig_and_definite_integral() -> None:
    x = sr.S("x")
    assert sr.sin(sr.pi).simplify() == 0
    assert sr.cos(sr.pi).simplify() == -1
    assert sr.integrate(sr.sin(x), (x, 0, sr.pi)) == 2


def test_interactive_shorthands() -> None:
    x, y = sr.S("x", "y")
    assert sr.symbols("x y") == (x, y)
    assert sr.symbols("x, y") == (x, y)
    assert sr.S() == ()
    with pytest.raises(ValueError, match="does not split"):
        sr.S("x y")
    assert sr.Q(1, 3) + sr.Q(1, 6) == sr.rational(1, 2)
    assert sr.Q(5) == 5
    mat = sr.M([[x, sr.Q(1, 2)], [0, y]])
    assert isinstance(mat, sr.Matrix)
    assert mat.determinant() == x * y


def test_abc_predefined_symbols() -> None:
    from symrs.abc import A, Delta, Omega, alpha, lamda, theta, x, y
    from symrs.abc import E as abc_E
    from symrs.abc import pi as abc_pi

    assert x == sr.S("x") and y == sr.S("y")
    assert sr.S("A") == A and alpha == sr.S("alpha") and theta == sr.S("theta")
    assert lamda == sr.S("lamda") and Delta == sr.S("Delta") and Omega == sr.S("Omega")
    assert sr.abc.x == x
    assert "lamda" in sr.abc.greeks and len(sr.abc.greeks) == 24
    assert sr.expand((x + y) ** 2) == x**2 + 2 * x * y + y**2
    assert sr.diff(alpha * x**2, x) == 2 * alpha * x
    # Top-level constructors/constants are not shadowed by symrs.abc.
    assert callable(sr.E) and sr.E is not abc_E
    assert sr.pi is not abc_pi


def test_research_ergonomics_fixes() -> None:
    x, u, a = sr.symbols("x u a")

    # 1. Multivariate parametric polynomial and separable rational definite integration
    assert sr.integrate(x**2 * u**2, (u, -1, 1)) == sr.rational(2, 3) * x**2
    param_res = sr.integrate((x**2 + 1) * u**2 / (x + 2), (u, -1, 1))
    assert sr.cancel(param_res - sr.rational(2, 3) * (x**2 + 1) / (x + 2), conditions=False) == 0

    # 2. Removable endpoint poles in rational definite integration
    expr_removable = (x**2 - 1) * (sr.integer(1) / (x**2 - 1))
    assert sr.integrate(expr_removable, (x, -1, 1)) == sr.integer(2)

    # 3. Optional conditions=False on cancel and together
    canceled_guarded = sr.cancel((x**2 - 1) / (x - 1))
    assert canceled_guarded.without_conditions() == x + 1
    assert canceled_guarded != x + 1
    canceled_clean = sr.cancel((x**2 - 1) / (x - 1), conditions=False)
    assert canceled_clean == x + 1
    assert canceled_clean.conditions == []
    tog_clean = sr.together(1 / x + 1 / u, conditions=False)
    assert tog_clean.conditions == []

    # 4. Higher-order Expr.diff, Polynomial.diff, and coeff extraction
    assert (x**4 + 3 * x**2 + 5).diff(x, 2) == 12 * x**2 + 6
    assert sr.coeff(a * x**3 + 2 * x**2 + 7, x, 3) == a
    assert (a * x**3 + 2 * x**2 + 7).coeff(x, 0) == 7
    assert (a * x**3 + 2 * x**2 + 7).coeff(x, 5) == 0

    # 5. Polynomial.degree() default, terms(), as_dict(), coeff(), diff(order)
    p_uni = sr.expand((x + 1) ** 3).to_polynomial([x])
    assert p_uni.degree() == 3
    assert p_uni.diff(x, 2).to_expr() == 6 * x + 6
    assert p_uni.coeff(x, 2) == 3
    p_multi = sr.polynomial("2*x^2*u + 3/5*u^3", [u, x])
    assert p_multi.degree() == 3
    assert p_multi.as_dict() == {(1, 2): sr.integer(2), (3, 0): sr.rational(3, 5)}
    assert dict(p_multi.terms()) == p_multi.as_dict()

    # 6. linsolve with parameter-guarded rational coefficients
    eq1 = sr.cancel(x / a - 1)
    eq2 = u + 2 * x - 3
    sols = sr.linsolve([eq1, eq2], [x, u])
    assert len(sols) == 1
    assert sols[0][x] == a
    assert sr.expand(sols[0][u] - (3 - 2 * a)) == 0

    # 7. Folded Wigner square as_rational()
    w = sr.quantum.wigner_3j((4, 4, 4), (0, 0, 0))
    assert (w * w).as_rational() == Fraction(2, 35)
