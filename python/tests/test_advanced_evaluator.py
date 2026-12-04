"""Behavioural tests for complex, arbitrary-precision and compiled evaluation."""

from __future__ import annotations

import cmath
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from fractions import Fraction

import pytest
import symrs
from symrs import (
    ComplexFloat,
    E,
    Evaluator,
    Expression,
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
    assert float(Float("0.1", decimal_digits=60)) == 0.1
    assert Float(Fraction(3, 4)) == Float(0.75)
    assert Float(Decimal("2.5")) == Float(2.5)
    assert Float(Fraction(1, 3)).decimal(6) == "0.333333"


def test_float_arithmetic_and_exact_ratio() -> None:
    third = Float("0.1") + Float("0.2")
    assert third == Float("0.3")
    assert (Float(2) ** 3) == Float(8)
    assert (Float(1) / Float(3)).as_rational() == (1, 3)
    assert (Float("1.5") * 2) == Float(3)
    assert abs(Float(-2)) == Float(2)


def test_high_precision_display_keeps_requested_digits() -> None:
    value = Float("0.1", decimal_digits=60)
    assert float(value) == 0.1
    assert len((Float(1) / Float(7)).decimal(40)) >= 40
    assert Float("0.1", decimal_digits=60).decimal_digits == 60


def test_complex_float_parts_and_arithmetic() -> None:
    value = ComplexFloat(3, 4)
    assert float(value.real) == 3.0
    assert float(value.imag) == 4.0
    assert complex(value) == 3 + 4j
    assert abs(value) == Float(5)
    assert (ComplexFloat(1, 2) * ComplexFloat(3, 4)) == ComplexFloat(-5, 10)
    assert (ComplexFloat(1, 1) + ComplexFloat(2, -1)) == ComplexFloat(3, 0)
    assert (ComplexFloat(1, 1) / ComplexFloat(1, -1)) == ComplexFloat(0, 1)
    assert complex(ComplexFloat(2)) == 2 + 0j
    assert "ComplexFloat" in repr(value)
    assert "-3-4j" in str(-value)


def test_n_builds_exact_expressions() -> None:
    assert isinstance(N(22), symrs.Expr)
    assert N(22) / 7 == symrs.rational(22, 7)
    assert N("1/3") == symrs.rational(1, 3)
    assert N(Fraction(5, 2)) == symrs.rational(5, 2)
    assert N(0.5) == symrs.rational(1, 2)


def test_to_float_evaluates_constants() -> None:
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 60
    pi = E("pi").to_float(30)
    assert isinstance(pi, Float)
    assert abs(mp.mpf(str(pi)) - mp.pi) < mp.mpf("1e-25")
    euler = E("exp(1)").to_float(30)
    assert abs(mp.mpf(str(euler)) - mp.e) < mp.mpf("1e-25")
    third = E("1/3").to_float(30)
    assert abs(mp.mpf(str(third)) - mp.mpf(1) / 3) < mp.mpf("1e-25")
    root = E("sqrt(2)").to_float(30)
    assert abs(mp.mpf(str(root)) - mp.sqrt(2)) < mp.mpf("1e-25")
    trig = E("sin(1) + cos(2) + log(3)").to_float(30)
    expected = mp.sin(1) + mp.cos(2) + mp.log(3)
    assert abs(mp.mpf(str(trig)) - expected) < mp.mpf("1e-20")


def test_to_float_keeps_free_symbols_and_folds_the_constant_part() -> None:
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 60
    x = S("x")
    folded = E("x + 1/3 + pi + exp(1)").to_float(20)
    assert isinstance(folded, symrs.Expr)
    text = str(folded)
    assert "x" in text
    constant = folded.replace(x, 0)
    value = constant.eval_f64({})
    expected = float(1 / 3 + math.pi + math.e)
    assert abs(value - expected) < 1e-15
    assert folded.replace(x, 0).eval_f64({}) == pytest.approx(expected)


def test_evaluate_with_real_bindings() -> None:
    x, f = S("x", "f")
    result = E("cos(x)*3 + f(2)").evaluate({x: 1, f(2): 4.0})
    assert isinstance(result, float)
    assert result == pytest.approx(math.cos(1) * 3 + 4)


def test_evaluate_with_subexpression_bindings() -> None:
    x, y, f = S("x", "y", "f")
    expression = E("f(2) + x*y + g(3)")
    assert expression.evaluate({f(2): 5.0, x: 2.0, y: 3.0, E("g(3)"): 1.0}) == pytest.approx(12.0)


def test_evaluate_with_complex_bindings() -> None:
    x, f = S("x", "f")
    result = E("cos(x)*3 + f(2)").evaluate({x: 1 + 2j, f(2): 4.0})
    assert isinstance(result, complex)
    assert result == pytest.approx(3 * cmath.cos(1 + 2j) + 4)


def test_evaluate_high_precision_matches_mpmath() -> None:
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 90
    x = S("x")
    value = E("cos(x)").evaluate(
        {x: Float("0.1", decimal_digits=60)}, decimal_digit_precision=60
    )
    assert isinstance(value, ComplexFloat)
    reference = mp.cos(mp.mpf("0.1"))
    assert abs(mp.mpf(str(value.real)) - reference) < mp.mpf("1e-55")

    complex_value = E("exp(I*x)").evaluate(
        {x: ComplexFloat(1, 2, decimal_digits=60)}, decimal_digit_precision=60
    )
    assert isinstance(complex_value, ComplexFloat)
    reference = mp.exp(1j * (1 + 2j))
    assert abs(mp.mpf(str(complex_value.real)) - mp.re(reference)) < mp.mpf("1e-50")
    assert abs(mp.mpf(str(complex_value.imag)) - mp.im(reference)) < mp.mpf("1e-50")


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
    assert E("double(x) + 1").evaluate({x: 3.0}) == pytest.approx(7.0)
    assert E("double(x)").evaluate({x: 1 + 1j}) == pytest.approx(2 + 2j)
    precise = E("double(x)").evaluate(
        {x: Float("0.1", decimal_digits=50)}, decimal_digit_precision=50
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


def test_multiple_outputs_share_common_subexpressions() -> None:
    x, y = S("x", "y")
    evaluator = Expression.evaluator_multiple([E("x*x + y"), E("x*x*y")], [x, y])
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
    evaluator = Expression.evaluator_multiple([E("x + y"), E("x*y")], [x, y])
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


def test_optimize_native_alias() -> None:
    x = S("x")
    compiled = E("x^2 + 1").evaluator([x]).optimize_native()
    assert rows(compiled.evaluate([[5.0]])) == [[26.0]]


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
    evaluator = Expression.evaluator_multiple(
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
    result = E("x - 18446744073709551616 + y").evaluate(
        {x: large, y: Fraction(1, 3)}, decimal_digit_precision=60
    )
    assert result == ComplexFloat(Fraction(4, 3))
    assert E("x").evaluate({x: Fraction(1, 4)}) == 0.25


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
    evaluator = Expression.evaluator_multiple([E("x + 1"), E("x*x")], [x])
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
    evaluator = Expression.evaluator_multiple(expressions, [x, y])
    serial = np.concatenate([
        evaluator.evaluate(points[start : start + 2_000], mode=mode)
        for start in range(0, len(points), 2_000)
    ])
    with ThreadPoolExecutor(max_workers=2) as pool:
        parallel = pool.submit(evaluator.evaluate, points, mode=mode)
        reversed_parallel = pool.submit(evaluator.evaluate, points[::-1], mode=mode)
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
    ev = Expression.evaluator_multiple([x + y * symrs.I, (x + y * symrs.I) ** 2, x / 3], [x, y])
    outputs = ev.evaluate_with_prec([Float('0.1', decimal_digits=50), Float('0.2', decimal_digits=50)], 50)
    assert len(outputs) == 3
    assert isinstance(outputs[0], ComplexFloat)
    assert isinstance(outputs[1], ComplexFloat)
    assert isinstance(outputs[2], Float)
    assert abs(complex(outputs[1]) - (0.1 + 0.2j) ** 2) < 1e-15
    assert str(outputs[2]).startswith('0.0333333333333333333333')
    # Complex inputs also work directly through evaluate_with_prec
    c_ev = Expression.evaluator_multiple([x ** 2, x ** -1], [x])
    c_out = c_ev.evaluate_with_prec([1 + 2j], 40)
    assert len(c_out) == 2
    assert abs(complex(c_out[0]) - (-3 + 4j)) < 1e-15
    assert abs(complex(c_out[1]) - (0.2 - 0.4j)) < 1e-15


def test_decimal_complex_zero_power_and_native_complex_ipow() -> None:
    z = S('z')
    assert (z ** 2).evaluate({z: ComplexFloat(0, 0, decimal_digits=40)}, decimal_digit_precision=40) == ComplexFloat(0, 0)
    ev = Expression.evaluator_multiple([z ** 2, z ** 3, z ** 5], [z])
    native = ev.native_compile(opt_level=2, mode='complex', function_name='ipow_zero_test')
    out = rows(native.evaluate([[0j], [1 + 2j]]))
    assert out[0] == [0j, 0j, 0j]
    assert abs(out[1][0] - (1 + 2j) ** 2) < 1e-14
    assert abs(out[1][1] - (1 + 2j) ** 3) < 1e-14
    assert abs(out[1][2] - (1 + 2j) ** 5) < 1e-13
