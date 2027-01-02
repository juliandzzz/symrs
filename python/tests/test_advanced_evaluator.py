"""Behavioural tests for complex, arbitrary-precision and compiled evaluation."""

from __future__ import annotations

import cmath
import ctypes
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from fractions import Fraction
from types import MappingProxyType, SimpleNamespace
from typing import Literal
from unittest.mock import Mock

import pytest
import symrs
from symrs import (
    ComplexFloat,
    E,
    Evaluator,
    Float,
    FunctionDefinition,
    N,
    NativeEvaluator,
    S,
)


def rows(result) -> list[list[float]]:
    """Normalises a NumPy array or nested list to nested lists."""
    if hasattr(result, "tolist"):
        result = result.tolist()
    return [list(row) for row in result]


def test_float_accepts_every_documented_input() -> None:
    assert float(Float(1)) == 1.0
    assert float(Float(0.5)) == 0.5
    value = Float("0.1", decimal_digits=60)
    assert float(value) == 0.1
    assert value.decimal_digits == 60
    assert Float(Fraction(3, 4)) == Float(0.75)
    assert Float(Decimal("2.5")) == Float(2.5)


def test_float_arithmetic_and_exact_ratio() -> None:
    third = Float("0.1") + Float("0.2")
    assert third == Float("0.3")
    assert (Float(2) ** 3) == Float(8)
    ratio = (Float(1) / Float(3)).as_rational()
    assert isinstance(ratio, Fraction) and ratio == Fraction(1, 3)
    assert (Float("1.5") * 2) == Float(3)
    assert abs(Float(-2)) == Float(2)


def test_complex_float_parts_and_arithmetic() -> None:
    value = ComplexFloat(3, imag=4)
    assert float(value.real) == 3.0
    assert float(value.imag) == 4.0
    assert complex(value) == 3 + 4j
    assert abs(value) == Float(5)
    assert (ComplexFloat(1, imag=2) * ComplexFloat(3, imag=4)) == ComplexFloat(-5, imag=10)
    assert (ComplexFloat(1, imag=1) + ComplexFloat(2, imag=-1)) == ComplexFloat(3, imag=0)
    assert (ComplexFloat(1, imag=1) / ComplexFloat(1, imag=-1)) == ComplexFloat(0, imag=1)
    assert complex(ComplexFloat(2)) == 2 + 0j


def test_complex_float_preserves_precision_and_native_conversions() -> None:
    expr = symrs.pi + symrs.I * symrs.Q(1, 3)
    value = ComplexFloat(expr, 50)
    assert value.decimal_digits == 50
    pi = Fraction("3.1415926535897932384626433832795028841971693993751")
    assert abs(value.real.as_rational() - pi) < Fraction(1, 10**48)
    assert abs(Float(symrs.pi, 50).as_rational() - pi) < Fraction(1, 10**48)
    assert abs(value.imag.as_rational() - Fraction(1, 3)) < Fraction(1, 10**48)
    assert complex(expr) == pytest.approx(complex(math.pi, 1 / 3))
    assert complex(symrs.pi) == pytest.approx(math.pi)
    assert Float(symrs.pi).decimal_digits == ComplexFloat(expr).decimal_digits == 16
    assert ComplexFloat(value, 50) == value
    assert ComplexFloat(value.real, 50).real == value.real
    assert ComplexFloat(2**80 + 1, 50).real.as_rational() == 2**80 + 1
    assert ComplexFloat(0.1).real.as_rational() == Fraction(0.1)
    assert complex(ComplexFloat(1 + 2j)) == 1 + 2j


def test_numeric_conversions_reject_open_or_nonreal_expressions() -> None:
    x = S("x")
    with pytest.raises(TypeError, match="symbolic"):
        complex(x + 1)
    for constructor in (Float, ComplexFloat):
        with pytest.raises(ValueError, match="free variables"):
            constructor(x + 1)
        with pytest.raises(ValueError, match="decimal digits"):
            constructor(symrs.pi, 0)
    with pytest.raises(ValueError, match="non-real"):
        Float(symrs.I)


def test_evalf_dispatches_on_mapping_not_its_contents() -> None:
    x = S("x")
    expr = E("x + 1")
    assert isinstance(expr.evalf(), symrs.Expr)
    assert expr.evalf(digits=30) == expr.evalf(30)
    closed = E("2").evalf({})
    assert isinstance(closed, float) and closed == 2.0
    assert expr.evalf(bindings=MappingProxyType({x: 2})) == 3.0
    precise = expr.evalf({x: 2}, 50)
    assert isinstance(precise, ComplexFloat) and precise.decimal_digits == 50
    assert precise == 3
    with pytest.raises(TypeError, match="multiple values"):
        expr.evalf(10, digits=20)  # ty: ignore[no-matching-overload]


def test_n_builds_exact_expressions() -> None:
    assert isinstance(N(22), symrs.Expr)
    assert N(22) / 7 == symrs.rational(22, 7)
    assert N("1/3") == symrs.rational(1, 3)
    assert N(Fraction(5, 2)) == symrs.rational(5, 2)
    assert N(0.5) == symrs.rational(1, 2)


def _mp_value(mp, value: Float):
    return mp.mpf(value.numerator) / value.denominator


def test_float_evaluates_constants() -> None:
    mp = pytest.importorskip("mpmath").mp.clone()
    mp.dps = 60
    pi = Float(E("pi"), 30)
    assert isinstance(pi, Float)
    assert abs(_mp_value(mp, pi) - mp.pi) < mp.mpf("1e-25")
    euler = Float(E("exp(1)"), 30)
    assert abs(_mp_value(mp, euler) - mp.e) < mp.mpf("1e-25")
    third = Float(E("1/3"), 30)
    assert abs(_mp_value(mp, third) - mp.mpf(1) / 3) < mp.mpf("1e-25")
    root = Float(E("sqrt(2)"), 30)
    assert abs(_mp_value(mp, root) - mp.sqrt(2)) < mp.mpf("1e-25")
    trig = Float(E("sin(1) + cos(2) + log(3)"), 30)
    expected = mp.sin(1) + mp.cos(2) + mp.log(3)
    assert abs(_mp_value(mp, trig) - expected) < mp.mpf("1e-20")


def test_evalf_keeps_free_symbols_and_folds_the_constant_part() -> None:
    x = S("x")
    folded = E("x + 1/3 + pi + exp(1)").evalf(20)
    assert isinstance(folded, symrs.Expr)
    assert folded.free_symbols() == [x]
    constant = folded.replace(x, 0)
    value = constant.eval_f64({})
    expected = float(1 / 3 + math.pi + math.e)
    assert abs(value - expected) < 1e-15


def test_evalf_with_real_bindings() -> None:
    x, f = S("x", "f")
    result = E("cos(x)*3 + f(2)").evalf({x: 1, f(2): 4.0})
    assert isinstance(result, float)
    assert result == pytest.approx(math.cos(1) * 3 + 4)


def test_evalf_with_subexpression_bindings() -> None:
    x, y, f = S("x", "y", "f")
    expression = E("f(2) + x*y + g(3)")
    assert expression.evalf({f(2): 5.0, x: 2.0, y: 3.0, E("g(3)"): 1.0}) == pytest.approx(12.0)


def test_evalf_with_complex_bindings() -> None:
    x, f = S("x", "f")
    result = E("cos(x)*3 + f(2)").evalf({x: 1 + 2j, f(2): 4.0})
    assert isinstance(result, complex)
    assert result == pytest.approx(3 * cmath.cos(1 + 2j) + 4)


def test_evalf_high_precision_matches_mpmath() -> None:
    mp = pytest.importorskip("mpmath").mp.clone()
    mp.dps = 90
    x = S("x")
    value = E("cos(x)").evalf(
        {x: Float("0.1", decimal_digits=60)}, digits=60
    )
    assert isinstance(value, ComplexFloat)
    reference = mp.cos(mp.mpf("0.1"))
    assert abs(_mp_value(mp, value.real) - reference) < mp.mpf("1e-55")

    complex_value = E("exp(I*x)").evalf(
        {x: ComplexFloat(1, 60, imag=2)}, digits=60
    )
    assert isinstance(complex_value, ComplexFloat)
    reference = mp.exp(1j * (1 + 2j))
    assert abs(_mp_value(mp, complex_value.real) - mp.re(reference)) < mp.mpf("1e-50")
    assert abs(_mp_value(mp, complex_value.imag) - mp.im(reference)) < mp.mpf("1e-50")


def test_custom_numeric_callbacks_work_in_both_evaluators() -> None:
    S(
        "double",
        eval={
            "float": lambda value: 2.0 * value,
            "complex": lambda value: 2.0 * value,
            "decimal": lambda value: Float(2) * value,
            "decimal_complex": lambda value: ComplexFloat(2) * value,
        },
    )
    x = S("x")
    assert E("double(x) + 1").evalf({x: 3.0}) == pytest.approx(7.0)
    assert E("double(x)").evalf({x: 1 + 1j}) == pytest.approx(2 + 2j)
    precise = E("double(x)").evalf(
        {x: Float("0.1", decimal_digits=50)}, digits=50
    )
    assert isinstance(precise, ComplexFloat)
    assert abs(float(precise.real) - 0.2) < 1e-30
    evaluator = E("double(x) + 1").evaluator([x])
    assert rows(evaluator.evaluate([[3.0]])) == [[7.0]]


def test_evaluator_accepts_two_dimensional_inputs() -> None:
    numpy = pytest.importorskip("numpy")
    x, y = S("x", "y")
    evaluator = E("x*y + x^2").evaluator([x, y])
    assert rows(evaluator.evaluate([[1.0, 2.0], [3.0, 4.0]])) == [[3.0], [21.0]]
    array = numpy.array([1.0, 2.0, 3.0, 4.0]).reshape((2, 2))
    assert rows(evaluator.evaluate(array)) == [[3.0], [21.0]]
    assert rows(evaluator.evaluate([[5.0, 6.0]])) == [[55.0]]
    assert rows(evaluator.evaluate(numpy.array([[2.0, 2.0]]))) == [[8.0]]


def test_conditional_evaluation() -> None:
    x, y, z = S("x", "y", "z")
    evaluator = E("if(y, x*x + z*z + x*z*z, x*x + 3)").evaluator([x, y, z])
    assert rows(evaluator.evaluate([[3.0, 1.0, 2.0]])) == [[25.0]]
    assert rows(evaluator.evaluate([[3.0, 0.0, 2.0]])) == [[12.0]]


def test_evaluator_treats_an_iterable_expr_as_one_output() -> None:
    x = S("x")
    expression = x**2 + 1
    result = Evaluator(expression, [x])
    assert result.output_count == 1
    assert rows(result.evaluate([[3.0]])) == [[10.0]]
    assert rows(Evaluator(iter((expression, x)), [x]).evaluate([[3.0]])) == [[10.0, 3.0]]


def test_multiple_outputs_share_common_subexpressions() -> None:
    x, y = S("x", "y")
    evaluator = Evaluator([E("x*x + y"), E("x*x*y")], [x, y])
    assert evaluator.output_count == 2
    assert rows(evaluator.evaluate([[3.0, 1.0]])) == [[10.0, 9.0]]
    single = E("x*x + y").evaluator([x, y])
    assert evaluator.temporary_count < 2 * single.temporary_count


def test_sub_functions_inlined_and_stored() -> None:
    f, x, y, z = S("f", "x", "y", "z")
    definition = FunctionDefinition(f, [y, z], E("y*y + z"))
    inlined = E("f(x, 3)").evaluator([x], functions=[definition])
    assert inlined.sub_evaluators == []
    assert rows(inlined.evaluate([[4.0]])) == [[19.0]]

    stored = FunctionDefinition(f, [y, z], E("y*y + z"), inlining="never")
    called = E("f(x, 3) + f(2, 3)").evaluator([x], functions=[stored])
    assert len(called.sub_evaluators) == 1
    assert all(sub.function == "f" for sub in called.sub_evaluators)
    assert all(sub.tags == [] for sub in called.sub_evaluators)
    assert all(len(sub.evaluator.instructions) == 2 for sub in called.sub_evaluators)
    assert rows(called.evaluate([[4.0]])) == [[26.0]]


def test_instruction_program_round_trip() -> None:
    x, y = S("x", "y")
    evaluator = E("x*x + y").evaluator([x, y])
    program = evaluator.get_instructions()
    assert program.input_count == 2
    assert program.output_count == 1
    assert program.temporary_count == evaluator.instruction_count
    assert len(program.instructions) == program.temporary_count
    assert program.instructions[-1].opcode == "add"
    assert program.constants == []
    rebuilt = Evaluator.from_instructions(program)
    assert rows(rebuilt.evaluate([[3.0, 4.0]])) == rows(evaluator.evaluate([[3.0, 4.0]]))


def test_instruction_program_with_constants_and_subfunctions() -> None:
    f, x, y = S("f", "x", "y")
    definition = FunctionDefinition(f, [y], E("2*y + 1"), inlining="never")
    evaluator = E("f(x) + 0.25").evaluator([x], functions=[definition])
    program = evaluator.get_instructions()
    assert 0.25 in program.constants
    assert program.sub_evaluators[0].function == "f"
    assert len(program.sub_evaluators[0].evaluator.instructions) == 4
    rebuilt = Evaluator.from_instructions(program)
    assert rows(rebuilt.evaluate([[3.0]])) == [[7.25]]


def test_dualize_first_order() -> None:
    x, y = S("x", "y")
    evaluator = E("x^2 + y*x").evaluator([x, y])
    dual = evaluator.dualize([[0, 0], [1, 0], [0, 1]])
    assert dual.input_count == 6
    assert dual.output_count == 3
    result = rows(dual.evaluate([[2.0, 1.0, 0.0, 3.0, 0.0, 1.0]]))
    assert result == [[10.0, 7.0, 2.0]]


def test_dualize_higher_order() -> None:
    x = S("x")
    evaluator = E("x^3").evaluator([x])
    dual = evaluator.dualize([[0], [1], [2]])
    assert rows(dual.evaluate([[2.0, 1.0, 0.0]])) == [[8.0, 12.0, 6.0]]


def test_dualize_supports_elementary_operations() -> None:
    sympy = pytest.importorskip("sympy")
    x = S("x")
    expression = E("sin(x)*exp(x) + cos(x) + log(x) + sqrt(x) + 1/x + x^2")
    dual = expression.evaluator([x]).dualize([[0], [1], [2]])
    point = 2.0
    values = rows(dual.evaluate([[point, 1.0, 0.0]]))[0]
    symbol = sympy.Symbol("x")
    reference = sympy.sin(symbol) * sympy.exp(symbol) + sympy.cos(symbol) + sympy.log(symbol)
    reference += sympy.sqrt(symbol) + 1 / symbol + symbol**2
    assert values[0] == pytest.approx(float(reference.subs(symbol, point)))
    assert values[1] == pytest.approx(float(sympy.diff(reference, symbol).subs(symbol, point)))
    second = sympy.diff(reference, symbol, 2).subs(symbol, point) / 2
    assert values[2] == pytest.approx(float(second))


def test_dualize_division_and_negative_powers() -> None:
    x = S("x")
    dual = E("1/(1 + x)").evaluator([x]).dualize([[0], [1]])
    values = rows(dual.evaluate([[1.0, 1.0]]))[0]
    assert values[0] == pytest.approx(0.5)
    assert values[1] == pytest.approx(-0.25)


@pytest.mark.parametrize("mode", ["real", "complex"])
def test_native_runtime_checks_compound_denominator(mode: Literal["real", "complex"]) -> None:
    evaluator = E("1 / (x + y)").evaluator(["x", "y"])
    with pytest.raises(ValueError, match="does not support source domain condition"):
        evaluator.native_compile(mode=mode)
    kernel = evaluator.native_compile(mode=mode, domain_checks="runtime")
    assert kernel.evaluate([[1.0, 2.0]])[0][0] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="nonzero condition at point 1"):
        kernel.evaluate([[1.0, 2.0], [1.0, -1.0]])
    if mode == "complex":
        assert kernel.evaluate([[1.0 + 1j, -1.0]])[0][0] == pytest.approx(-1j)


def test_native_domain_policy_selection(tmp_path) -> None:
    evaluator = E("1 / (x + y)").evaluator(["x", "y"])
    with pytest.raises(ValueError, match="domain_checks"):
        evaluator.native_compile(domain_checks="bogus")  # ty: ignore[invalid-argument-type]
    fast = evaluator.native_compile(domain_checks="unchecked")
    assert fast.evaluate([[1.0, 2.0]])[0][0] == pytest.approx(1 / 3)
    checked = evaluator.compile(
        "ratio", tmp_path / "ratio.c", tmp_path / "ratio.so", domain_checks="runtime"
    )
    with pytest.raises(ValueError, match="nonzero condition"):
        checked.evaluate([[1.0, -1.0]])


def test_without_domain_checks_returns_independent_evaluator() -> None:
    np = pytest.importorskip("numpy")
    evaluator = E("1 / (x + y)").evaluator(["x", "y"])
    fast = evaluator.without_domain_checks()
    points = np.array([[1.0, 2.0], [1.0, 3.0]])
    np.testing.assert_allclose(fast.evaluate(points), [[1 / 3], [1 / 4]])
    np.testing.assert_allclose(fast.native_compile().evaluate(points), fast.evaluate(points))
    with pytest.raises(ValueError, match="source domain condition"):
        evaluator.native_compile()
    with pytest.raises(ValueError):
        evaluator.evaluate([[1.0, -1.0]])


def test_guarded_sub_function_checks_call_arguments() -> None:
    x, f = S("x", "guarded_ratio")
    definition = FunctionDefinition(f, [x], E("1 / (1 + x)"), inlining="never")
    evaluator = E("guarded_ratio(2*x)").evaluator([x], functions=[definition])
    checked = evaluator.native_compile(domain_checks="runtime")
    assert checked.evaluate([[1.0]])[0][0] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="nonzero condition"):
        checked.evaluate([[-0.5]])
    fast = evaluator.without_domain_checks()
    assert fast.native_compile().evaluate([[1.0]])[0][0] == pytest.approx(1 / 3)


def test_native_compile_and_cross_process_load(tmp_path) -> None:
    x = S("x")
    evaluator = E("x^2 + 1").evaluator([x])
    c_path = tmp_path / "kernel.c"
    so_path = tmp_path / "kernel.so"
    compiled = evaluator.compile("kernel", str(c_path), str(so_path))
    assert isinstance(compiled, NativeEvaluator)
    assert compiled.input_count == 1
    assert compiled.output_count == 1
    assert rows(compiled.evaluate([[5.0]])) == [[26.0]]
    source = c_path.read_text()
    assert "kernel_input_count" in source and "kernel_output_count" in source
    assert "kernel_eval(" in source

    script = (
        "import symrs\n"
        f"compiled = symrs.NativeEvaluator.load({str(so_path)!r}, 'kernel')\n"
        "print(compiled.evaluate([[5.0]]).tolist())\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[[26.0]]"


def test_native_compile_multi_output_and_batch(tmp_path) -> None:
    numpy = pytest.importorskip("numpy")
    x, y = S("x", "y")
    evaluator = Evaluator([E("x + y"), E("x*y")], [x, y])
    so_path = tmp_path / "multi.so"
    compiled = evaluator.compile("multi", str(tmp_path / "multi.c"), str(so_path))
    assert compiled.output_count == 2
    points = numpy.array([[1.0, 2.0], [3.0, 4.0]])
    assert rows(compiled.evaluate(points)) == [[3.0, 2.0], [7.0, 12.0]]


def test_native_compile_complex_mode(tmp_path) -> None:
    x = S("x")
    evaluator = E("exp(I*x)").evaluator([x])
    so_path = tmp_path / "complex.so"
    compiled = evaluator.compile(
        "ckernel", str(tmp_path / "complex.c"), str(so_path), mode="complex"
    )
    assert compiled.is_complex
    values = compiled.evaluate([[0.0], [math.pi]])
    assert values[0][0] == pytest.approx(1 + 0j)
    assert values[1][0] == pytest.approx(-1 + 0j)


def test_native_compile_matches_interpreted(tmp_path) -> None:
    x, y = S("x", "y")
    evaluator = E("sin(x)*cos(y) + exp(x/y)").evaluator([x, y])
    compiled = evaluator.native_compile(function_name="kernel")
    points = [[0.5, 2.0], [1.5, 3.0], [-0.5, 4.0]]
    expected = rows(evaluator.evaluate(points))
    actual = rows(compiled.evaluate(points))
    for expected_row, actual_row in zip(expected, actual):
        assert actual_row[0] == pytest.approx(expected_row[0], rel=1e-12)


@pytest.mark.parametrize("missing", ["input_count", "output_count", "complex_mode", "eval_parallel", "parallel_safe"])
def test_native_load_rejects_missing_kernel_exports(monkeypatch, missing) -> None:
    exports = ("input_count", "output_count", "complex_mode", "eval", "eval_parallel", "parallel_safe")
    library = SimpleNamespace(**{f"kernel_{name}": Mock(return_value=1) for name in exports if name != missing})
    monkeypatch.setattr(ctypes, "CDLL", lambda path: library)
    with pytest.raises(AttributeError, match=f"kernel_{missing}"):
        NativeEvaluator.load("kernel.so", "kernel")


def test_native_compile_rejects_callbacks(tmp_path) -> None:
    double = S("double_compile_probe", eval={"float": lambda value: 2.0 * value})
    x = S("x")
    evaluator = E("double_compile_probe(x)").evaluator([x])
    with pytest.raises(ValueError):
        evaluator.compile("kernel", str(tmp_path / "k.c"), str(tmp_path / "k.so"))
    del double


def test_native_nested_sub_functions_and_complex_outputs(tmp_path) -> None:
    x, f, g = S("x", "sub_outer", "sub_inner")
    inner = FunctionDefinition(g, [x], E("x*x + 1"), inlining="never")
    outer = FunctionDefinition(f, [x], E("sub_inner(x) + 2"), inlining="never")
    evaluator = Evaluator(
        [E("sub_outer(x) + x"), E("sub_inner(x) - x")], [x], functions=[outer, inner]
    )
    real = evaluator.compile("nested_real", str(tmp_path / "real.c"), str(tmp_path / "real.so"))
    assert rows(real.evaluate([[2.0]])) == [[9.0, 3.0]]
    compiled = evaluator.compile(
        "nested_complex", str(tmp_path / "complex.c"), str(tmp_path / "complex.so"), mode="complex"
    )
    assert rows(compiled.evaluate([[2j]]))[0] == pytest.approx([-1 + 2j, -3 - 2j])


def test_recursive_sub_functions_are_rejected() -> None:
    x, f = S("x", "recursive_f")
    recursive = E("recursive_f(x)")
    definition = FunctionDefinition(f, [x], recursive, inlining="never")
    with pytest.raises(ValueError, match="recursive sub-function"):
        recursive.evaluator([x], functions=[definition])


def test_jet_index_zero_may_follow_derivative_slots() -> None:
    x = S("x")
    jet = E("if(x, x^2 + 5, 0)").evaluator([x]).dualize([[1], [0], [2]])
    assert rows(jet.evaluate([[1.0, 2.0, 0.0]])) == [[4.0, 9.0, 1.0]]


def test_conditional_does_not_evaluate_the_inactive_branch() -> None:
    def unavailable(value):
        pytest.fail(f"inactive branch received {value}")

    S("branch_unavailable", eval={"float": unavailable})
    x = S("x")
    evaluator = E("if(x, x + 7, branch_unavailable(x))").evaluator([x])
    assert rows(evaluator.evaluate([[2.0]])) == [[9.0]]
    jet = E("if(x, x + 7, log(x - 3))").evaluator([x]).dualize([[0], [1]])
    assert rows(jet.evaluate([[2.0, 1.0]])) == [[9.0, 1.0]]


def test_explicit_precision_preserves_large_integer_and_fraction_inputs() -> None:
    x, y = S("x", "y")
    large = 2**64 + 1
    result = E("x - 18446744073709551616 + y").evalf(
        {x: large, y: Fraction(1, 3)}, digits=60
    )
    assert result == ComplexFloat(Fraction(4, 3))
    assert E("x").evalf({x: Fraction(1, 4)}) == 0.25


def test_rational_power_reads_the_constant_pool_in_ir() -> None:
    x = S("x")
    result = E("x^(1/3)").evaluator([x]).evaluate([[8.0]])
    assert rows(result)[0] == pytest.approx([2.0])


def test_dualized_program_round_trip_and_native_rejection() -> None:
    x = S("x")
    dual = E("x^2").evaluator([x]).dualize([[0], [1]])
    program = dual.get_instructions()
    assert (program.input_count, program.output_count) == (2, 2)
    rebuilt = Evaluator.from_instructions(program)
    assert rows(rebuilt.evaluate([[3.0, 1.0]])) == [[9.0, 6.0]]
    with pytest.raises(ValueError, match="does not support jet evaluators"):
        rebuilt.native_compile()


def test_empty_batch_retains_output_shape() -> None:
    np = pytest.importorskip("numpy")
    x = S("x")
    evaluator = Evaluator([E("x + 1"), E("x*x")], [x])
    batch = np.empty((0, 1))
    assert evaluator.evaluate(batch).shape == (0, 2)
    assert evaluator.native_compile().evaluate(batch).shape == (0, 2)


def test_sparse_jet_indices_include_necessary_intermediate_orders() -> None:
    x = S("x")
    dual = E("x^3").evaluator([x]).dualize([[3], [0], [1]])
    assert rows(dual.evaluate([[0.0, 2.0, 1.0]])) == [[1.0, 8.0, 12.0]]
    with pytest.raises(ValueError, match="same dimension"):
        E("x^3").evaluator([x]).dualize([[0], [1, 0]])


@pytest.mark.parametrize("mode", ["real", "complex"])
def test_large_evaluator_batches_match_serial_bits(mode) -> None:
    np = pytest.importorskip("numpy")
    x, y = S("x", "y")
    expressions = [E("if(y, cos(x) + x*y, x)"), E("exp(x*y) - y^2")]
    a = np.linspace(-1.0, 1.0, 10_000)
    a[0] = -0.0
    b = np.arange(10_000) % 7 / 8.0
    if mode == "complex":
        expressions.append(E("I*(x + y)"))
        a = a.astype(np.complex128)
        a.imag = a.real / 4.0
        b = b + 0.125j * b
    points = np.column_stack((a, b))
    evaluator = Evaluator(expressions, [x, y])
    serial = np.concatenate([
        evaluator.evaluate(points[start : start + 2_000], mode=mode)
        for start in range(0, len(points), 2_000)
    ])
    with ThreadPoolExecutor(max_workers=2) as pool:
        parallel = pool.submit(lambda: evaluator.evaluate(points, mode=mode))
        reversed_parallel = pool.submit(lambda: evaluator.evaluate(points[::-1], mode=mode))
        assert parallel.result().tobytes() == serial.tobytes()
        assert reversed_parallel.result().tobytes() == serial[::-1].tobytes()


def test_large_batch_keeps_nested_python_callbacks_ordered() -> None:
    seen = []

    def record(value):
        seen.append(value)
        return value + 1

    callback, call, x = S("record_ray_batch", "wrapped_ray_batch", "x")
    S("record_ray_batch", eval={"float": record, "complex": record})
    definition = FunctionDefinition(call, [x], callback(x), inlining="never")
    evaluator = call(x).evaluator([x], functions=[definition])
    points = [[index] for index in range(4_096)]
    assert rows(evaluator.evaluate(points)) == [[index + 1] for index in range(4_096)]
    assert seen == list(range(4_096))
    assert rows(evaluator.evaluate([[2j]], mode="complex")) == [[1 + 2j]]
    assert seen[-1] == 2j


def test_large_compiled_columns_and_rows_match_point_bits() -> None:
    np = pytest.importorskip("numpy")
    x, y = S("x", "y")
    expression = E("sin(x) + y^2 - x*y").compile([x, y])
    a = np.linspace(-0.5, 0.5, 10_000)
    b = np.linspace(0.5, 1.5, 10_000)
    points = list(zip(a, b))
    expected = np.asarray([expression.eval_point(point) for point in points]).tobytes()
    assert np.asarray(expression.eval_rows(points)).tobytes() == expected
    assert np.asarray(expression.eval_batch([a, b])).tobytes() == expected


def test_evaluate_with_prec_multi_output_and_complex_ir() -> None:
    x, y = S('x', 'y')
    ev = Evaluator([x + y * symrs.I, (x + y * symrs.I) ** 2, x / 3], [x, y])
    outputs = ev.evaluate_with_prec([Float('0.1', decimal_digits=50), Float('0.2', decimal_digits=50)], 50)
    assert len(outputs) == 3
    assert isinstance(outputs[0], ComplexFloat)
    assert isinstance(outputs[1], ComplexFloat)
    assert isinstance(outputs[2], Float)
    assert abs(complex(outputs[1]) - (0.1 + 0.2j) ** 2) < 1e-15
    assert abs(outputs[2].as_rational() - Fraction(1, 30)) < Fraction(1, 10**23)
    # Complex inputs also work directly through evaluate_with_prec
    c_ev = Evaluator([x ** 2, x ** -1], [x])
    c_out = c_ev.evaluate_with_prec([1 + 2j], 40)
    assert len(c_out) == 2
    assert abs(complex(c_out[0]) - (-3 + 4j)) < 1e-15
    assert abs(complex(c_out[1]) - (0.2 - 0.4j)) < 1e-15


def test_decimal_complex_zero_power_and_native_complex_ipow() -> None:
    z = S('z')
    assert (z**2).evalf({z: ComplexFloat(0, 40)}, digits=40) == ComplexFloat(0)
    ev = Evaluator([z ** 2, z ** 3, z ** 5], [z])
    native = ev.native_compile(opt_level=2, mode='complex', function_name='ipow_zero_test')
    out = rows(native.evaluate([[0j], [1 + 2j]]))
    assert out[0] == [0j, 0j, 0j]
    assert abs(out[1][0] - (1 + 2j) ** 2) < 1e-14
    assert abs(out[1][1] - (1 + 2j) ** 3) < 1e-14
    assert abs(out[1][2] - (1 + 2j) ** 5) < 1e-13
