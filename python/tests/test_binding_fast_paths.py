"""Exercise exact compact arithmetic and guarded binary64 evaluation at the Python boundary."""

from __future__ import annotations

import math
from fractions import Fraction
from itertools import chain

import pytest
import symrs as sr
from symrs import logic, verify

x, y = sr.symbols("x y")


@pytest.mark.parametrize(
    ("expression", "valid", "expected", "invalid", "message"),
    [
        (1 / x, 2.0, 0.5, 0.0, "nonzero condition"),
        (sr.asin(x), 1.0, math.pi / 2, 2.0, "symrs::math::real_closed_unit_interval"),
        (sr.acos(x), -1.0, math.pi, -2.0, "symrs::math::real_closed_unit_interval"),
        (sr.func("ArcCosh", x), 1.0, 0.0, 0.5, "symrs::math::real_arccosh_domain"),
        (sr.special.atanh(x).without_conditions(), 0.0, 0.0, -1.0, "symrs::math::real_open_unit_interval"),
        (sr.sqrt(x).without_conditions(), 4.0, 2.0, -4.0, "rational power base"),
        ((1 / x).without_conditions(), 2.0, 0.5, -0.0, "nonzero condition"),
        (sr.sqrt(x), 0.0, 0.0, -1.0, "symrs::math::real_rational_power_domain"),
        (sr.log(x), 2.0, math.log(2.0), 0.0, "real logarithm requires a positive argument"),
        (sr.cancel((x**2 - 1) / (x - 1)), 2.0, 3.0, 1.0, "nonzero condition"),
    ],
)
def test_guarded_binary64_checks_all_layouts(expression, valid, expected, invalid, message):
    compiled = expression.compile(["x"])
    assert not compiled.uses_fallback
    assert compiled.scratch_slots() is not None
    assert compiled.eval_f64({"x": valid}) == pytest.approx(expected)
    assert compiled.eval_point([valid]) == pytest.approx(expected)
    assert compiled.eval_rows([[valid]]) == pytest.approx([expected])
    assert compiled.eval_batch([[valid]]) == pytest.approx([expected])
    for bad in (invalid, math.inf, math.nan):
        for method, values, kwargs in [
            (compiled.eval_f64, {"x": bad}, {}),
            (compiled.eval_point, [bad], {}),
            (compiled.eval_batch, [[valid, bad]], {}),
            (compiled.eval_rows, [[valid], [bad]], {}),
            (compiled.eval_stream_columns, [[valid, bad]], {"chunk_size": 1}),
            (compiled.eval_stream_rows, [[valid], [bad]], {"chunk_size": 1}),
        ]:
            with pytest.raises(ValueError) as error:
                method(values, **kwargs)
            assert str(error.value) == f"source domain condition is false: {message}"
    for emit in (compiled.to_c, compiled.to_rust):
        with pytest.raises(ValueError, match="domain conditions"):
            emit("guarded")


@pytest.mark.parametrize("count", [1024, 32768])
def test_rational_sweeps_stay_optimized(count: int) -> None:
    compiled = (1 / (1 + x**2)).compile(["x"])
    assert not compiled.uses_fallback
    assert compiled.op_counts()["muls"] > 0
    values = [i / 1024 for i in range(count)]
    expected = [1 / (1 + v * v) for v in values]
    assert compiled.eval_batch([values]) == pytest.approx(expected)
    chunks = compiled.eval_stream_rows(((v,) for v in values), chunk_size=227)
    assert list(chain.from_iterable(chunks)) == pytest.approx(expected)


def test_guard_only_variables_use_declared_order_and_reject_missing_inputs() -> None:
    expression = sr.cancel((x**2 - 1) / (x - 1)) + y
    compiled = expression.compile(["y", "x"])
    assert not compiled.uses_fallback
    assert compiled.eval_point([1, 2]) == 4
    with pytest.raises(ValueError, match="nonzero condition"):
        compiled.eval_point([2, 1])
    with pytest.raises(ValueError, match="declare symbol"):
        (x / x).compile([])


def test_scaled_compact_polynomial_arithmetic_and_sparse_views() -> None:
    a = sr.polynomial("x^2/2 + x*y/3 - 1/5", [y, x])
    b = (x / 7 - y / 11).to_polynomial([y, x])
    assert (a + b - b) == a
    assert (a - b).to_expr() == (a.to_expr() - b.to_expr()).expand()
    assert (a + (-a)).term_count == 0
    assert (a * b).div_exact(b) == a
    assert (a * b).to_expr() == (a.to_expr() * b.to_expr()).expand()
    assert a.diff(x).to_expr() == x + y / 3
    assert a.diff(x, 2).to_expr() == 1
    assert a.diff(y, 10**6).term_count == 0
    assert a.diff(x, 0) == a
    assert a.coeff(x) == y / 3
    assert a.coeff(x, 2) == sr.Q(1, 2)
    assert a.coeff("absent", 0) == a.to_expr()
    assert a.coeff("absent", 1) == 0
    assert a.as_dict() == {(0, 2): sr.Q(1, 2), (1, 1): sr.Q(1, 3), (0, 0): sr.Q(-1, 5)}
    assert a.variables == ["y", "x"]
    assert (a * b).gcd(b).to_expr() == x - 7 * y / 11
    assert (a - a).gcd(b).to_expr() == x - 7 * y / 11
    assert (a - a).gcd(a - a).term_count == 0
    with pytest.raises(ValueError, match="not exact"):
        a.div_exact(b)
    with pytest.raises(ValueError, match="zero polynomial"):
        a.div_exact(a - a)


def test_monic_gcd_and_exact_division_with_wide_rationals() -> None:
    denominator = 2**135 + 7
    common = (-3 * x + 5 * y**2).to_polynomial()
    scaled = ((-3 * x + 5 * y**2) / denominator).to_polynomial()
    quotient = scaled.div_exact(common)
    assert quotient.to_expr() == sr.Q(1, denominator)
    assert scaled.gcd(common).to_expr() == x - sr.Q(5, 3) * y**2
    assert quotient.variables == ["x", "y"]


def test_expansion_fails_explicitly_for_exponent_overflow() -> None:
    oversized = x ** (1 << 32)
    for expand in (
        oversized.expand,
        sr.M([[oversized]]).expand,
        lambda: sr.batch_expand([oversized]),
    ):
        with pytest.raises(ValueError, match="exponent overflow"):
            expand()
    assert sr.M([[(x + 1) ** 2]]).expand() == sr.M([[1 + 2 * x + x**2]])


@pytest.mark.parametrize("exponent", [1 << 12, 5000])
def test_large_matrix_powers_follow_the_kernel_budget(exponent: int) -> None:
    shear = sr.M([[1, 1], [0, 1]])
    assert shear**exponent == sr.M([[1, exponent], [0, 1]])


@pytest.mark.parametrize("size", [5, 7])
def test_explicit_sos_options_match_default_quartic_capacity(size: int) -> None:
    target = "1 + " + " + ".join(f"x{i}^4" for i in range(size))
    certificate = verify.decompose_sos(target, options=verify.SosOptions())
    assert certificate is not None and certificate.verify(target)
    sparse = verify.decompose_sos(target, options=verify.SosOptions(max_columns=128))
    assert sparse is not None and sparse.verify(target)
    with pytest.raises(ValueError, match="column limit"):
        verify.decompose_sos(target, options=verify.SosOptions(max_columns=size))


def test_herbrand_generation_defaults_to_four_levels() -> None:
    fol = logic.fol
    term = fol.FolTerm
    variable = term.variable("x")
    atom = fol.FolFormula.predicate(
        "P", [variable, term.function("f", [variable]), term.constant("a")]
    )
    clauses = fol.FolFormula.forall("x", atom).skolemize().clauses()
    for generate in (fol.herbrand_universe, fol.herbrand_expansion):
        assert len(generate(clauses)) == 5
        assert len(generate(clauses, max_depth=2)) == 3


def test_intrinsic_domains_survive_mixed_guard_compilation() -> None:
    compiled = (sr.asin(x) + 1 / x).compile([x])
    assert not compiled.uses_fallback
    assert compiled.eval_point([0.5]) == pytest.approx(math.asin(0.5) + 2)
    with pytest.raises(ValueError, match="real_closed_unit_interval"):
        compiled.eval_rows([[0.5], [2.0]])
    with pytest.raises(ValueError, match="nonzero condition"):
        compiled.eval_rows([[0.5], [0.0]])


def test_quadrant_angle_domain_excludes_only_origin() -> None:
    compiled = sr.func("atan2", x, y).compile([x, y])
    assert not compiled.uses_fallback
    assert math.isfinite(compiled.eval_point([-1, 0]))
    with pytest.raises(ValueError, match="is undefined"):
        compiled.eval_point([0, 0])


@pytest.mark.parametrize("ring", [None, [x, y], [y, x]])
def test_unused_polynomial_axes_do_not_affect_equality_or_hashing(ring) -> None:
    p = sr.polynomial
    variable = p("x", ring)
    zero, one = p("0"), p("1")
    names = [str(v) for v in ring] if ring else ["x"]
    key = (0,) * len(names)
    for value, expected in (
        (variable - variable, zero),
        (variable.diff("x"), one),
        (variable.div_exact(variable), one),
    ):
        assert value == expected == p(str(expected.to_expr()), ring)
        assert hash(value) == hash(expected)
        assert value.to_expr() == expected.to_expr()
        assert value.variables == names
        assert value.terms() == ([(key, sr.E("1"))] if expected == one else [])
    reduced = p("x + y", [y, x]) - p("x", [y, x])
    assert reduced == p("y")
    assert reduced.terms() == [((1, 0), sr.E("1"))]
    assert reduced.variables == ["y", "x"]
    assert reduced.degree(x) == 0


def test_degree_exceeds_the_single_axis_limit() -> None:
    p = sr.polynomial(x ** (2**31) * y ** (2**31))
    assert p.degree() == 2**32
    assert p.degree(x) == p.degree(y) == 2**31
    assert p.degree("z") is None
    assert (p - p).degree() is None


def test_ieee_compilation_is_explicit_and_never_uses_the_strict_fallback() -> None:
    expression = sr.sqrt(x)
    with pytest.raises(ValueError, match="domain"):
        expression.without_conditions().compile([x]).eval_point([-2.0])
    ieee = expression.compile([x], strict_domain=False)
    assert not ieee.uses_fallback
    assert math.isnan(ieee.eval_point([-2.0]))
    first, *rest = ieee.eval_batch([[-2.0, 0.0, 1.0]])
    assert math.isnan(first) and rest == [0.0, 1.0]
    with pytest.raises(ValueError):
        sr.gamma(x).compile([x], strict_domain=False)


@pytest.mark.parametrize("depth", [12, 24, 48])
def test_shared_dag_numeric_evaluation_and_constant_folding(depth: int) -> None:
    expression = x
    expected = 0.25
    for _ in range(depth):
        expression = sr.sin(expression) + sr.cos(expression)
        expected = math.sin(expected) + math.cos(expected)
    evaluator = sr.Evaluator([expression, expression], [x])
    assert evaluator.instruction_count == 3 * depth
    assert list(evaluator.evaluate([[0.25]])[0]) == pytest.approx([expected, expected])
    assert expression.evalf({x: 0.25}) == pytest.approx(expected)
    folded = (expression + sr.pi).evalf(20)
    assert folded.evalf({x: 0.25}) == pytest.approx(expected + math.pi)


def test_inlined_function_dag_cache_is_scoped_to_its_arguments() -> None:
    f = sr.Symbol("dag_kernel")
    body = sr.sin(y) + sr.cos(y)
    definition = sr.FunctionDefinition(f, [y], body)
    evaluator = sr.Evaluator([f(x), f(x + 1)], [x], functions=[definition])
    row = evaluator.evaluate([[0.0]])[0]
    assert list(row) == pytest.approx([1.0, math.sin(1.0) + math.cos(1.0)])


@pytest.mark.parametrize("depth", [20, 40, 80, 160])
def test_nested_log_taps_share_the_value_program(depth: int) -> None:
    expression = x
    for _ in range(depth):
        expression = 1 + sr.log(expression)
    compiled = expression.compile([x])
    assert not compiled.uses_fallback
    assert compiled.instruction_count <= 3 * depth + 2
    assert compiled.op_counts()["calls"] == depth
    points = [1.0] * 1031
    assert compiled.eval_batch([points]) == points
    assert compiled.eval_rows([[value] for value in points]) == points
    points[-1] = 0.1  # The first log is valid, the second is not.
    with pytest.raises(ValueError, match="positive argument"):
        compiled.eval_batch([points])
    with pytest.raises(ValueError, match="positive argument"):
        compiled.eval_rows([[value] for value in points])


def test_cached_rounded_operand_still_triggers_adaptive_precision() -> None:
    # The condition evaluates the exponential first. Its reuse in the sum must
    # still flag the loss of all 60 leading digits and force a precision retry.
    value = sr.exp(sr.Q(1, 10**60))
    scaled = sr.func("if", value, value - 1, -999) * 10**60
    rounded = sr.Float(scaled, 40).as_rational()
    assert abs(rounded - 1) < Fraction(1, 10**40)


def test_constant_numeric_dag_is_evaluated_once_per_precision() -> None:
    expression = sr.Q(1, 4)
    expected = 0.25
    for _ in range(28):
        expression = sr.sin(expression) + sr.cos(expression)
        expected = math.sin(expected) + math.cos(expected)
    assert float(sr.Float(expression, 20)) == pytest.approx(expected)
