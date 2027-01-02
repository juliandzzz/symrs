"""Text and LaTeX contracts for expressions, numeric values and solver results."""

from fractions import Fraction

import pytest
import symrs as sr
from symrs import E, Float, PrintMode, S, Symbol, diff, simplify, sqrt, symbols
from symrs.real_geometry import exists


def test_symbol_and_signed_constants() -> None:
    x = Symbol("x")
    assert str(x) == "x" and "Expr" in repr(x)
    positive, negative = sr.oo, -sr.oo

    assert repr(positive) == str(positive) == "oo"
    assert repr(negative) == str(negative) == "-oo"
    assert repr(sr.Reals) == "Reals"


def test_registry_and_transformer_reprs() -> None:
    registry = sr.SymbolRegistry()
    registry.register("tensor", ["symmetric", "linear"])
    assert "SymbolRegistry" in repr(registry)
    assert "SymbolAttributes" in repr(registry.attributes("tensor"))
    assert repr(sr.Transformer()) == "Transformer()"


def test_print_callback_handles_cas_latex_and_fallback():
    def print_head(expr, *, mode):
        if expr.function_args() == [E(0)]:
            return None
        return r"star" if mode == PrintMode.Latex else "sparkle"

    f = Symbol("m6_print", print=print_head)

    assert f(1).format() == "sparkle"
    assert f(1).format(mode=PrintMode.Symrs) == "sparkle"
    assert f(1).to_latex() == r"star"
    assert format(f(1), "latex") == r"star"
    assert r"star" in (f(1) + 1).to_latex()
    assert f(0).format() == "m6_print(0)"


def test_latex_groups_nested_power_bases_for_katex() -> None:
    x = Symbol("x")
    expr = sr.risch(sr.E("1 / (1 + x^4)"), x, special=True).antiderivative
    assert expr is not None
    rendered = expr.to_latex()
    assert "}^{" not in rendered
    assert "}^{{" not in rendered
    nested = sr.pow_rational(2, 1, 2) ** 2
    assert "}^{{" not in nested.to_latex()
    assert "}^" not in nested.to_latex()
    assert r"\text{\textbackslash}" in (sr.Symbol("a\\b") + 1).to_latex()
    assert r"\{" in (sr.Symbol("a{b") + 1).to_latex()
    assert r"\}" in (sr.Symbol("a}b") + 1).to_latex()
    assert r"\text{\textasciicircum}" in (sr.Symbol("x^2") ** 3).to_latex()
    h = sr.Symbol(
        "h_katex_pow", print=lambda _e, mode: "x^{2}" if mode == sr.PrintMode.Latex else None
    )
    assert (h(x) ** 3).to_latex() == "{x^{2}}^{3}"


def test_rich_latex_display() -> None:
    x = S("x")
    expression = E("(x+1)^2/(x-y)")
    rendered = expression._repr_latex_()
    assert rendered.startswith("$") and rendered.endswith("$")
    assert "\\frac" in rendered
    poly = E("(x+1)^2").to_polynomial()
    assert poly._repr_latex_().startswith("$")
    _, overview, _ = (x / (x + 1)).integrate_with_steps(x)
    assert str(overview)
    assert overview._repr_latex_().startswith("$")
    mat_latex = sr.Matrix([[1, x], [0, 2]])._repr_latex_()
    assert mat_latex.startswith("$") and r"\begin{bmatrix}" in mat_latex
    eq_latex = sr.Eq(x**2, 4)._repr_latex_()
    assert eq_latex.startswith("$") and "=" in eq_latex
    assert sr.pi.to_latex() == r"\pi"
    assert sr.I.to_latex() == "i"
    assert sr.sqrt(x).to_latex() == r"\sqrt{x}"
    assert (1 / sr.sqrt(x)).to_latex() == r"\frac{1}{\sqrt{x}}"
    assert sr.abs(x).to_latex() == r"\left|x\right|"
    assert sr.sin(sr.abc.theta).to_latex() == r"\sin\left(\theta\right)"
    assert sr.abc.lamda.to_latex() == r"\lambda"
    assert str(sr.Matrix([[1, 2], [3, 4]])) == "Matrix([[1, 2], [3, 4]])"
    assert str(sr.Eq(x**2, 4)) == "x^2 == 4"


def test_domain_conditions_deduplicated_and_symbol_assumptions_pretty_printed() -> None:
    x, D = symbols("x D", positive=True)
    expr = simplify(diff(D**2 * (1 - sqrt(1 - x**2 / D**2)), x))
    assert len(expr.conditions) == len(set(expr.conditions))
    assert not any("symbol_assumption" in c for c in expr.conditions)
    assert "positive(D)" in expr.conditions
    assert "positive(x)" in expr.conditions
    assert "symbol_assumption" not in str(expr)
    assert "positive(D)" in str(expr)


def test_real_formula_str_repr_and_to_latex() -> None:
    t, c = symbols("t c")
    qf = exists(t, (t > 0) & (t**2 - 2 * c * t + 1 < 0)).eliminate_quantifiers()
    assert "object at 0x" not in str(qf)
    assert "object at 0x" not in repr(qf)
    assert "c^2" in str(qf)
    assert repr(qf).startswith("RealFormula(")
    assert r"\land" in qf.to_latex()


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


def test_algebraic_witness_identifies_its_root() -> None:
    x = Symbol("x")
    witness = sr.exists(x, sr.Eq(x**2, 2) & (x > 0)).decide().witness
    assert witness is not None
    root = witness["x"]
    assert "RootOf(" in repr(root)
    assert "RootOf(" in str(root)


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


def test_real_and_complex_float_representations() -> None:
    assert str(Float(3)) == "3"
    assert "Float" in repr(Float(3))
    assert Float(Fraction(1, 3)).decimal(6) == "0.333333"
    assert len((Float(1) / Float(7)).decimal(40)) >= 40
    value = sr.ComplexFloat(3, imag=4)
    assert "ComplexFloat" in repr(value)
    assert "-3-4j" in str(-value)


def test_float_format_supports_standard_numeric_specifiers() -> None:
    val = Float(sr.Q(1, 3), 8)
    assert f"{val:.4f}" == "0.3333"
    assert f"{val:10.3f}" == "     0.333"
    assert f"{val:.4e}" == "3.3333e-01"
    assert f"{val:.4g}" == "0.3333"
    assert f"{val:.2%}" == "33.33%"
    assert f"{val}" == str(val)
    hi = Float(sr.Q(1, 3), 40)
    assert f"{hi:.30f}" == "0.333333333333333333333333333333"
    assert f"{sr.Float('12345.678'):,.2f}" == "12,345.68"
    with pytest.raises(ValueError):
        format(val, "bad")
