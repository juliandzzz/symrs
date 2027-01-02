"""Regressions where a symbolic result crosses a parser, verifier, or domain boundary."""

from __future__ import annotations

import ast
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import symrs as sr
from symrs.calculus import risch
from symrs.ntheory import resultant
from symrs.real_geometry import wu_prove_theorem


@pytest.mark.parametrize(
    ("source", "lower", "upper", "twice_area"),
    [("Abs(x)", 0, 1, 1), ("Abs(-x)", -1, 0, 1), ("Abs(x-1)", 0, 2, 2)],
)
def test_affine_absolute_value_at_and_between_bounds(
    source: str, lower: int, upper: int, twice_area: int
) -> None:
    assert sr.integrate(sr.E(source), ("x", lower, upper)) == sr.Q(twice_area, 2)


def test_frullani_keeps_parameter_guard_but_eliminates_bound_variable() -> None:
    x, a = sr.symbols("x", "a")
    source = (a / a) * (sr.exp(-x) - sr.exp(-2 * x)) / x
    value = sr.integrate(source, (x, 0, sr.oo))
    assert value.without_conditions() == sr.log(2).without_conditions()
    assert "nonzero(a)" in value.conditions
    assert value.eval_f64({a: 1.0}) == pytest.approx(math.log(2))


def test_simultaneous_trigonometric_identities_count_each_constant_once() -> None:
    source = sr.E("1 + tan(x)^2 - sec(x)^2 + cot(x)^2 - csc(x)^2")
    assert sr.simplify(source).without_conditions() == -1


def test_log_product_retains_both_reciprocals_and_their_domains() -> None:
    result = sr.simplify(sr.E("log(exp(t)*x^(-1)*y^(-1))"))
    assert result.without_conditions() == sr.E("t - log(x) - log(y)").without_conditions()
    for name in ("x", "y"):
        assert f"symrs::math::real_positive({name})" in result.conditions


def test_parser_keeps_guard_on_canceled_exponent() -> None:
    x = sr.Symbol("x")
    parsed = sr.E("2^(x/x)")
    assert parsed.without_conditions() == 2
    assert "nonzero(x)" in parsed.conditions
    assert set(parsed.conditions) == set((sr.E(2) ** (x / x)).conditions)


def test_cotangent_identity_does_not_remove_a_pole() -> None:
    pole = sr.E("cot(0)^2 - csc(0)^2")
    assert sr.simplify(pole) == pole
    symbolic = sr.simplify(sr.E("cot(x)^2 - csc(x)^2"))
    assert symbolic.without_conditions() == -1
    assert "nonzero(sin(x))" in symbolic.conditions


@pytest.mark.parametrize("function", [sr.besselj, sr.polylog])
def test_special_function_keeps_canceled_order_guard(function) -> None:
    x = sr.Symbol("x")
    guarded = function(x / x, 0)
    assert "nonzero(x)" in guarded.conditions
    assert guarded.without_conditions() == function(1, 0).without_conditions()


def test_risch_keeps_declarations_from_the_variable_alone() -> None:
    x = sr.S("x", positive=True)
    primitive = risch(1, x).antiderivative
    assert primitive is not None
    assert primitive.without_conditions() == sr.Symbol("x")
    assert "positive(x)" in primitive.conditions


def test_reserved_risch_coordinate_cannot_capture_free_parameter() -> None:
    x, t = sr.symbols("x", "risch::t0")
    nested = risch(sr.exp(x) + sr.exp(t - sr.exp(x)), x)
    assert nested.status in {"unsupported", "non_elementary"}
    assert nested.antiderivative is None

    source = sr.exp(x) + sr.log(1 + t)
    elementary = risch(source, x)
    assert elementary.status != "non_elementary"
    assert elementary.certificate is None
    if elementary.status == "elementary":
        assert elementary.antiderivative is not None
        assert sr.diff(elementary.antiderivative, x).equals(source)


def test_resultant_with_nonunit_intermediate_leading_coefficient() -> None:
    x = sr.Symbol("x")
    assert resultant(x**4 + 2 * x**2 + x + 1, x**3 + 1, x) == 9


def test_wu_nine_variable_product_is_not_identically_zero() -> None:
    names = [f"x{i}" for i in range(9)]
    proof = wu_prove_theorem([], "*".join(names), names)
    assert proof.status == "disproved"
    assert proof.counterexample is not None
    assert [name for name, _ in proof.counterexample] == names


def test_evaluator_rejects_duplicate_guard_coordinates() -> None:
    x = sr.Symbol("x")
    with pytest.raises(ValueError, match="duplicate variable x"):
        (x + x / x).evaluator([x, x])


def test_evaluator_rejects_underflow_in_coefficients_and_exponents() -> None:
    x = sr.Symbol("x")
    tiny = sr.Q(1, 1 << 1200)
    for expression in (tiny * x, x**tiny):
        with pytest.raises(ValueError, match="underflows the binary64 range"):
            expression.evaluator([x])


def test_polynomial_orders_reject_repeated_variables() -> None:
    x = sr.Symbol("x")
    with pytest.raises(ValueError, match="duplicate variable x"):
        x.to_polynomial([x, x])
    with pytest.raises(ValueError, match="duplicate variable x"):
        sr.polynomial(x, vars=[x, "x"])


def test_vegas_discrete_rejects_reentrant_channel_borrow() -> None:
    grid = sr.NumericalIntegrator.continuous(1, 4)

    def callback(_sample: sr.Sample) -> float:
        sr.NumericalIntegrator.discrete([grid])
        return 1.0

    with pytest.raises(RuntimeError, match="mutably borrowed"):
        grid.integrate(callback, n_iter=1, n_samples=16)


@pytest.mark.parametrize("error", [RuntimeError, OverflowError])
def test_vegas_discrete_propagates_index_failure(error: type[Exception]) -> None:
    class BrokenCount:
        def __index__(self) -> int:
            raise error("index failed")

        def __iter__(self):
            yield sr.NumericalIntegrator.unit()

    with pytest.raises(error, match="index failed"):
        sr.NumericalIntegrator.discrete(BrokenCount())


def test_vegas_discrete_counts_all_descendants_before_cloning() -> None:
    grid = sr.NumericalIntegrator
    branch = grid.discrete([grid.discrete(256)])
    restored = grid.import_grid(branch.export_grid())
    with pytest.raises(ValueError, match="at most 65536"):
        grid.discrete([restored] * 256)


def test_imported_cube_root_on_a_positive_chart() -> None:
    sp = pytest.importorskip("sympy")
    source = sr.from_sympy(sp.Symbol("x", positive=True) ** sp.Rational(1, 3))
    assert isinstance(source, sr.Expr)
    primitive = sr.risch(source, "x", special=True).antiderivative
    assert primitive is not None
    assert sr.diff(primitive, "x").eval_f64({"x": 8}) == pytest.approx(2.0)
    # Generic SymPy powers use the complex principal branch, not the real odd root.
    principal = sp.Symbol("x") ** sp.Rational(1, 3)
    assert sr.to_sympy(sr.from_sympy(principal)) == principal


def test_negative_declaration_uses_a_real_logarithmic_primitive() -> None:
    x = sr.S("x", negative=True)
    primitive = sr.risch(1 / x, x, special=True).antiderivative
    assert primitive is not None
    assert primitive.eval_f64({x: -2}) - primitive.eval_f64({x: -1}) == pytest.approx(math.log(2))


def test_no_eager_pep604_type_aliases_on_python39() -> None:
    # Future annotations do not defer assignment RHSs, including unions inside tuple[...].
    package = Path(__file__).resolve().parents[1] / "symrs"
    violations = []
    for path in sorted(package.glob("*.py")):
        module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for statement in module.body:
            if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
                continue
            if not isinstance(statement.value, (ast.BinOp, ast.Subscript)):
                continue
            for node in ast.walk(statement.value):
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
                    violations.append(f"{path.name}:{node.lineno}: {ast.unparse(node)}")
    assert not violations, violations


def test_full_simplification_releases_gil_for_rayon_callbacks() -> None:
    subprocess.run(
        [sys.executable, __file__],
        env={**os.environ, "RAYON_NUM_THREADS": "2"},
        timeout=15,
        check=True,
    )


if __name__ == "__main__":
    from test_concurrency_regressions import _with_workers_in_python

    x, y = sr.symbols("x", "y")
    common = x**48 + y**48 + 1
    ratio = (common * (x + 1)).expand() / (common * (y + 1)).expand()
    result = _with_workers_in_python(lambda: sr.simplify(ratio, full=True))
    assert result.eval_f64({x: 1.0, y: 1.0}) == 1.0

    # The value cancels, leaving the same rational GCD inside a nonnegativity guard.
    root = ratio ** sr.Q(1, 2)
    guarded = root - root
    result = _with_workers_in_python(lambda: guarded.simplify(full=True))
    assert result.without_conditions() == 0 and result.conditions
