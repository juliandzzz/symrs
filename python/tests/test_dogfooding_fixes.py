"""Regression tests for real-world symbolic derivation dogfooding findings."""

from __future__ import annotations

from symrs import (
    Eq,
    S,
    diff,
    simplify,
    simplify_full,
    solve,
    solveset,
    sqrt,
    together,
)
from symrs.real_geometry import cad, decide_real_sentence, eliminate_quantifiers, exists, forall


def test_domain_conditions_deduplicated_and_symbol_assumptions_pretty_printed() -> None:
    x, D = S("x D", positive=True)
    expr = simplify(diff(D**2 * (1 - sqrt(1 - x**2 / D**2)), x))
    assert len(expr.conditions) == len(set(expr.conditions))
    assert not any("symbol_assumption" in c for c in expr.conditions)
    assert "positive(D)" in expr.conditions
    assert "positive(x)" in expr.conditions
    assert "symbol_assumption" not in str(expr)
    assert "positive(D)" in str(expr)


def test_fractional_powers_combine_in_simplify_simplify_full_and_together() -> None:
    x, D = S("x D", positive=True)
    d2 = diff(D**2 * (1 - sqrt(1 - x**2 / D**2)), x, 2)
    for fn in (simplify, simplify_full, together):
        assert str(fn(d2).without_conditions()) == "(1 - D^-2*x^2)^(-3/2)"

    a, b, z = S("a b z", positive=True)
    dz = diff((a**2 + z) / sqrt(2 * z + a**2 + b**2), z)
    for fn in (simplify, simplify_full, together):
        assert str(fn(dz).without_conditions()) == "(z + b^2)*(2*z + a^2 + b^2)^(-3/2)"


def test_solve_and_solveset_handle_parametric_and_concrete_radical_equations() -> None:
    x, D = S("x D", positive=True)
    lam, alpha, s = S("lam alpha s")
    eq = Eq((lam / alpha) * x / sqrt(1 - x**2 / D**2), s)

    roots = solve(eq, x)
    assert len(roots) == 2
    solution_set = solveset(eq, x).as_dict()
    assert solution_set["kind"] == "finite"
    assert len(solution_set["elements"]) == 2

    Dp, lp, ap, sp = S("D lam alpha s", positive=True)
    pos_roots = solve(Eq((lp / ap) * x / sqrt(1 - x**2 / Dp**2), sp), x)
    assert len(pos_roots) == 1

    y = S("y")
    assert solve(sqrt(y + 1) - 2, y) == [{y: 3}]
    assert solve(sqrt(y + 1) + 1, y) == []
    assert solve(sqrt(y) + sqrt(y + 3) - 3, y) == [{y: 1}]
    assert solve(sqrt(y) + sqrt(y + 3) - 1, y) == []
    assert solveset(sqrt(y + 1) - 2, y).as_dict()["kind"] == "finite"
    assert solveset(sqrt(y + 1) + 1, y).as_dict()["kind"] == "empty"


def test_real_formula_str_repr_and_to_latex() -> None:
    t, c = S("t c")
    qf = exists(t, (t > 0) & (t**2 - 2 * c * t + 1 < 0)).eliminate_quantifiers()
    assert "object at 0x" not in str(qf)
    assert "object at 0x" not in repr(qf)
    assert "c^2" in str(qf)
    assert repr(qf).startswith("RealFormula(")
    assert r"\land" in qf.to_latex()


def test_cad_decides_three_var_radical_squared_inequality_and_accepts_limits() -> None:
    w, t, q = S("w t q")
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
    qf = eliminate_quantifiers(exists(t, Eq(t**2, S("c"))), max_sylvester_dimension=32)
    assert qf.evaluate({"c": 4}) and not qf.evaluate({"c": -1})
    tree = cad(["x^2 - 2"], ["x"], max_sylvester_dimension=32)
    assert len(tree.cells_at(1)) == 5
