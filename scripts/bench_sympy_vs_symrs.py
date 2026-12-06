#!/usr/bin/env python3
"""Reproducible SymPy-vs-symrs Python benchmark suite.

Run with the development virtual environment active:

    python scripts/bench_sympy_vs_symrs.py
    python scripts/bench_sympy_vs_symrs.py --category algebra

Every benchmark reports the median wall-clock time of repeated runs after a
warm-up. SymPy and symrs receive identical mathematical input and results are
verified symbolically or numerically outside timed regions.

SymPy's global cache is cleared before every timed SymPy call so the
measurement reflects computation rather than a memoized repeat.
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Callable

import sympy
import symrs
from sympy.core.cache import clear_cache


def measure(
    function: Callable[[], object],
    repeats: int,
    inner: int = 1,
    prepare: Callable[[], object] | None = None,
) -> float:
    """Returns the median seconds per call after one warm-up call."""
    function()
    samples = []
    for _ in range(repeats):
        if prepare is not None:
            prepare()
        start = time.perf_counter()
        for _ in range(inner):
            function()
        samples.append((time.perf_counter() - start) / inner)
    return statistics.median(samples)


def format_seconds(seconds: float) -> str:
    if seconds < 1e-3:
        return f"{seconds * 1e6:.1f} us"
    if seconds < 1.0:
        return f"{seconds * 1e3:.2f} ms"
    return f"{seconds:.3f} s"


def from_sympy_expr(expression: sympy.Expr) -> symrs.Expr:
    converted = symrs.from_sympy(expression)
    if not isinstance(converted, symrs.Expr):
        raise SystemExit("expected finite SymRS expression")
    return converted


def check_equal(left: sympy.Expr, right: sympy.Expr, label: str) -> None:
    if sympy.simplify(left - right) != 0:
        raise SystemExit(f"{label}: benchmark results disagree")


def benchmark_expansion(repeats: int) -> tuple[float, float]:
    xs, ys, zs = sympy.symbols("x y z")
    sympy_expression = (xs + ys + zs + 1) ** 9
    symrs_expression = from_sympy_expr(sympy_expression)
    expected = sympy.expand(sympy_expression)
    actual = symrs.to_sympy(symrs_expression.expand())
    check_equal(actual, expected, "expansion")
    sympy_time = measure(lambda: sympy.expand(sympy_expression), repeats, prepare=clear_cache)
    symrs_time = measure(symrs_expression.expand, repeats)
    return sympy_time, symrs_time


def benchmark_gcd(repeats: int) -> tuple[float, float]:
    xs = sympy.Symbol("x")
    left = (xs - 1) ** 3 * (xs + 2) ** 5 * (xs**2 + 3) ** 2
    right = (xs - 1) ** 2 * (xs + 2) ** 4 * (xs**2 + 3)
    symrs_left = from_sympy_expr(left)
    symrs_right = from_sympy_expr(right)
    expected = sympy.gcd(left, right)
    actual = symrs.to_sympy(symrs_left.gcd(symrs_right))
    check_equal(actual, expected, "gcd")
    sympy_time = measure(lambda: sympy.gcd(left, right), repeats, prepare=clear_cache)
    symrs_time = measure(lambda: symrs_left.gcd(symrs_right), repeats)
    return sympy_time, symrs_time


def benchmark_factor(repeats: int) -> tuple[float, float]:
    xs = sympy.Symbol("x")
    factored = (xs - 1) ** 3 * (xs + 2) ** 5 * (xs**2 + 3) ** 2
    expanded = sympy.expand(factored)
    symrs_expression = from_sympy_expr(expanded)
    expected = sympy.factor(expanded)
    actual = symrs.to_sympy(symrs_expression.factor(symrs.Symbol("x")))
    check_equal(actual, expected, "factor")
    sympy_time = measure(lambda: sympy.factor(expanded), repeats, prepare=clear_cache)
    symrs_time = measure(lambda: symrs_expression.factor(symrs.Symbol("x")), repeats)
    return sympy_time, symrs_time


def benchmark_multivariate_factor(repeats: int) -> tuple[float, float]:
    x, y, z = sympy.symbols("x y z")
    expanded = sympy.expand((x + y + 1)**2 * (x**2 - y + 3) * (2 * x + 3 * y - z + 5))
    expression = from_sympy_expr(expanded)
    check_equal(
        symrs.to_sympy(expression.factor()), sympy.factor(expanded), "multivariate factor"
    )
    sympy_time = measure(lambda: sympy.factor(expanded), repeats, prepare=clear_cache)
    symrs_time = measure(expression.factor, repeats)
    return sympy_time, symrs_time


def benchmark_differentiation(repeats: int) -> tuple[float, float]:
    xs = sympy.Symbol("x")
    expression = sympy.sin(sympy.exp(xs)) * sympy.cos(sympy.log(1 + xs**2)) + (xs**2 + 1) ** 5
    symrs_expression = from_sympy_expr(expression)
    expected = sympy.diff(expression, xs)
    actual = symrs.to_sympy(symrs_expression.diff(symrs.Symbol("x")))
    check_equal(actual, expected, "differentiation")
    sympy_time = measure(lambda: sympy.diff(expression, xs), repeats, inner=4, prepare=clear_cache)
    symrs_time = measure(lambda: symrs_expression.diff(symrs.Symbol("x")), repeats, inner=4)
    return sympy_time, symrs_time


def benchmark_series(repeats: int) -> tuple[float, float]:
    xs = sympy.Symbol("x")
    expression = sympy.exp(xs) * sympy.sin(xs)
    symrs_expression = from_sympy_expr(expression)
    expected = sympy.series(expression, xs, 0, 21).removeO()
    actual = symrs.to_sympy(symrs_expression.series(symrs.Symbol("x"), 20))
    check_equal(actual, expected, "series")
    sympy_time = measure(
        lambda: sympy.series(expression, xs, 0, 21).removeO(),
        repeats,
        inner=3,
        prepare=clear_cache,
    )
    symrs_time = measure(lambda: symrs_expression.series(symrs.Symbol("x"), 20), repeats, inner=3)
    return sympy_time, symrs_time


def benchmark_compiled_evaluation(repeats: int) -> tuple[float, float]:
    xs, ys = sympy.symbols("x y")
    expression = (xs + ys) ** 4 + sympy.sin(xs) * sympy.cos(ys) + sympy.exp(xs * ys)
    symrs_expression = from_sympy_expr(expression)
    compiled = symrs_expression.compile([symrs.Symbol("x"), symrs.Symbol("y")])
    lambda_function = sympy.lambdify((xs, ys), expression, modules="math")
    points = [
        (0.1 + 0.001 * index, -0.2 + 0.001 * index)
        for index in range(2000)
    ]

    def evaluate_sympy() -> float:
        total = 0.0
        for first, second in points:
            total += float(lambda_function(first, second))
        return total

    def evaluate_symrs() -> float:
        total = 0.0
        for first, second in points:
            total += compiled.eval_f64({"x": first, "y": second})
        return total

    sympy_total = evaluate_sympy()
    symrs_total = evaluate_symrs()
    if abs(sympy_total - symrs_total) > 1e-8 * max(1.0, abs(sympy_total)):
        raise SystemExit("compiled evaluation: benchmark results disagree")
    sympy_time = measure(evaluate_sympy, repeats)
    symrs_time = measure(evaluate_symrs, repeats)
    return sympy_time, symrs_time


def benchmark_compiled_evaluation_positional(repeats: int) -> tuple[float, float]:
    xs, ys = sympy.symbols("x y")
    expression = (xs + ys) ** 4 + sympy.sin(xs) * sympy.cos(ys) + sympy.exp(xs * ys)
    symrs_expression = from_sympy_expr(expression)
    compiled = symrs_expression.compile([symrs.Symbol("x"), symrs.Symbol("y")])
    lambda_function = sympy.lambdify((xs, ys), expression, modules="math")
    points = [
        (0.1 + 0.001 * index, -0.2 + 0.001 * index)
        for index in range(2000)
    ]

    def evaluate_sympy() -> float:
        total = 0.0
        for first, second in points:
            total += float(lambda_function(first, second))
        return total

    def evaluate_symrs() -> float:
        total = 0.0
        for point in points:
            total += compiled.eval_point(point)
        return total

    sympy_total = evaluate_sympy()
    symrs_total = evaluate_symrs()
    if abs(sympy_total - symrs_total) > 1e-8 * max(1.0, abs(sympy_total)):
        raise SystemExit("compiled positional evaluation: benchmark results disagree")
    sympy_time = measure(evaluate_sympy, repeats)
    symrs_time = measure(evaluate_symrs, repeats)
    return sympy_time, symrs_time


def batch_points(count: int, dimensions: int) -> list[tuple[float, ...]]:
    """Deterministic points spanning a small positive analytic domain."""
    return [
        tuple(
            0.1 + 0.0001 * index * (dimension + 1) + 0.01 * dimension
            for dimension in range(dimensions)
        )
        for index in range(count)
    ]


def benchmark_batch_evaluation(
    label: str,
    sympy_expression: sympy.Expr,
    symrs_expression: symrs.Expr,
    symbols: tuple[sympy.Symbol, ...],
    points: list[tuple[float, ...]],
    repeats: int,
) -> tuple[float, float]:
    """Benchmarks one column-major batch and verifies every result."""
    lambda_function = sympy.lambdify(symbols, sympy_expression, modules="math")
    compiled = symrs_expression.compile([symrs.Symbol(symbol.name) for symbol in symbols])
    columns = [
        [point[index] for point in points] for index in range(len(symbols))
    ]
    expected = [float(lambda_function(*point)) for point in points]
    actual = compiled.eval_batch(columns)
    if len(actual) != len(expected):
        raise SystemExit(f"{label}: batch result length disagrees")
    deviation = max(abs(left - right) for left, right in zip(actual, expected))
    scale = max(1.0, max(abs(value) for value in expected))
    if deviation > 1e-9 * scale:
        raise SystemExit(f"{label}: batch results disagree by {deviation:.3e}")
    sympy_time = measure(
        lambda: sum(float(lambda_function(*point)) for point in points), repeats
    )
    symrs_time = measure(lambda: compiled.eval_batch(columns), repeats)
    return sympy_time, symrs_time


def batch_benchmarks() -> list[tuple[str, Callable[[int], tuple[float, float]]]]:
    """Builds 2,000- and 20,000-point batch benchmarks against SymPy lambdify."""
    x_sym, y_sym = sympy.symbols("x y")
    nested = (
        sympy.sin(x_sym) + sympy.cos(y_sym) + sympy.exp(-(x_sym**2))
    ) ** 4 + (x_sym * y_sym + 1) ** 3 + sympy.sin(
        sympy.sin(x_sym) + sympy.cos(y_sym)
    ) * sympy.cos(sympy.exp(-(x_sym**2))) + sympy.log(
        1 + x_sym**2 + y_sym**2
    )
    x_poly, y_poly, z_poly = sympy.symbols("x y z")
    expanded = sympy.expand((x_poly + y_poly + z_poly + 1) ** 4)
    cases = [
        ("nested analytic", nested, (x_sym, y_sym), 2),
        ("expanded polynomial", expanded, (x_poly, y_poly, z_poly), 3),
    ]
    benchmarks = []
    for name, sympy_expression, symbols, dimensions in cases:
        symrs_expression = from_sympy_expr(sympy_expression)
        for count in (2000, 20000):
            points = batch_points(count, dimensions)
            label = f"compiled batch {name} ({count} pts)"

            def run(
                repeats: int,
                *,
                label: str = label,
                sympy_expression: sympy.Expr = sympy_expression,
                symrs_expression: symrs.Expr = symrs_expression,
                symbols: tuple[sympy.Symbol, ...] = symbols,
                points: list[tuple[float, ...]] = points,
            ) -> tuple[float, float]:
                return benchmark_batch_evaluation(
                    label, sympy_expression, symrs_expression, symbols, points, repeats
                )

            benchmarks.append((label, run))
    return benchmarks


def symbolic_batch_benchmarks() -> list[tuple[str, Callable[[int], tuple[float, float]]]]:
    """Compares bulk Rust transformations with serial SymPy on distinct inputs."""
    x, y = sympy.symbols("x y")
    cx = symrs.Symbol("x")
    shifts = range(1, 97)
    cases = [
        ("batch differentiation", [(x**2 + y + sympy.sin(i*x))**3 for i in shifts],
         lambda expr: expr.diff(x), lambda exprs: symrs.batch_diff(exprs, cx)),
        ("batch expansion", [(x + i*y + 1)**6 for i in shifts],
         sympy.expand, symrs.batch_expand),
        ("batch simplification", [(x**2 - i*i)/(x-i) for i in shifts],
         sympy.simplify, symrs.batch_simplify),
        ("batch factorization", [sympy.expand((x-i)*(x+i)*(x**2+i*x+1)) for i in shifts],
         sympy.factor, symrs.batch_factor),
    ]

    def benchmark(
        label: str, inputs: list[sympy.Expr],
        sympy_transform: Callable[[sympy.Expr], sympy.Expr],
        symrs_transform: Callable[[list[symrs.Expr]], list[symrs.Expr]],
    ) -> Callable[[int], tuple[float, float]]:
        symrs_inputs = [from_sympy_expr(expr) for expr in inputs]

        def sympy_batch() -> list[sympy.Expr]:
            return [sympy_transform(expr) for expr in inputs]

        def symrs_batch() -> list[symrs.Expr]:
            return symrs_transform(symrs_inputs)

        expected_values, actual_values = sympy_batch(), symrs_batch()
        if len(expected_values) != len(actual_values):
            raise SystemExit(f"{label}: benchmark result counts disagree")
        for expected, actual in zip(expected_values, actual_values):
            check_equal(symrs.to_sympy(actual), expected, label)

        def run(repeats: int) -> tuple[float, float]:
            return measure(sympy_batch, repeats, prepare=clear_cache), measure(symrs_batch, repeats)

        return run

    return [(f"{case[0]} ({len(shifts)} exprs)", benchmark(*case)) for case in cases]


def elementary_integrands(xs: sympy.Symbol) -> list[tuple[str, sympy.Expr]]:
    """Returns 64 integrands spanning the elementary rule families."""
    quadratic = 2 * xs**2 + 2 * xs + 3
    positive = 3 * xs**2 + 2 * xs + 2
    line = 5 * xs - 2
    repeated = 4 * xs**2 - 4 * xs + 1
    shifted = xs + 2
    return [
        ("constant", sympy.Rational(7, 3)),
        ("variable", xs),
        ("square monomial", xs**2),
        ("seventh power monomial", xs**7),
        ("reciprocal monomial", 1 / xs),
        ("negative cube monomial", xs**-3),
        ("square root of x", sympy.sqrt(xs)),
        ("cube root of x", xs ** sympy.Rational(1, 3)),
        ("x to the minus five halves", xs ** sympy.Rational(-5, 2)),
        ("sum of different radicals", xs ** sympy.Rational(2, 5) + xs ** sympy.Rational(-1, 2)),
        ("affine reciprocal", 1 / line),
        ("affine fifth power", line**5),
        ("affine reciprocal cube", line**-3),
        ("affine three halves", line ** sympy.Rational(3, 2)),
        ("affine inverse root", line ** sympy.Rational(-1, 2)),
        ("affine square by monomial", xs**3 * line**2),
        ("affine cube over x", line**3 / xs),
        ("quadratic reciprocal", 1 / quadratic),
        ("real pole reciprocal", 1 / (xs**2 - 3 * xs + 2)),
        ("repeated root reciprocal", 1 / repeated),
        ("quadratic reciprocal squared", 1 / quadratic**2),
        ("repeated root reciprocal cubed", 1 / repeated**3),
        ("quadratic inverse radical", 1 / sympy.sqrt(quadratic)),
        ("positive quadratic inverse radical", 1 / sympy.sqrt(positive)),
        ("exterior inverse radical", 1 / sympy.sqrt(4 - xs**2)),
        ("quadratic radical", sympy.sqrt(quadratic)),
        ("linear over quadratic", (-xs + 4) / quadratic),
        ("quadratic over quadratic squared", (-2 * xs**2 + 3 * xs + 4) / quadratic**2),
        ("substituted cubic reciprocal", xs**2 / (xs**3 + 4)),
        ("substituted quartic radical", xs**3 / sympy.sqrt(xs**4 + 1)),
        ("exponential", sympy.exp(xs)),
        ("affine exponential", sympy.exp(3 * xs - 1)),
        ("monomial exponential", xs * sympy.exp(xs)),
        ("quartic exponential", xs**4 * sympy.exp(-xs + 2)),
        ("exponential sine", sympy.exp(-xs + 2) * sympy.sin(3 * xs - 1)),
        ("exponential cosine", sympy.exp(-xs + 2) * sympy.cos(3 * xs - 1)),
        ("logarithm", sympy.log(xs)),
        ("affine logarithm", sympy.log(5 * xs + 1)),
        ("quadratic logarithm", xs**2 * sympy.log(xs)),
        ("logarithm squared", sympy.log(5 * xs + 1) ** 2),
        ("logarithm over x", sympy.log(xs) / xs),
        ("reciprocal x logarithm", 1 / (xs * sympy.log(xs))),
        ("shifted sine", sympy.sin(shifted)),
        ("shifted cosine", sympy.cos(shifted)),
        ("shifted tangent", sympy.tan(shifted)),
        ("shifted cotangent", sympy.cot(shifted)),
        ("tangent secant", sympy.tan(shifted) * sympy.sec(shifted)),
        ("fifth sine power", sympy.sin(shifted) ** 5),
        ("sixth cosine power", sympy.cos(shifted) ** 6),
        ("fifth tangent power", sympy.tan(shifted) ** 5),
        ("cubic cotangent power", sympy.cot(shifted) ** 3),
        ("inverse sine squared", 1 / sympy.sin(shifted) ** 2),
        ("inverse cosine squared", 1 / sympy.cos(shifted) ** 2),
        ("cubic sine by squared cosine", sympy.sin(shifted) ** 3 * sympy.cos(shifted) ** 2),
        ("squared tangent by secant squared", sympy.tan(shifted) ** 2 * sympy.sec(shifted) ** 2),
        ("cotangent cosecant", sympy.cot(shifted) * sympy.csc(shifted)),
        ("hyperbolic sine", sympy.sinh(xs)),
        ("affine hyperbolic cosine", sympy.cosh(3 * xs - 1)),
        ("hyperbolic tangent", sympy.tanh(xs)),
        ("reciprocal square hyperbolic cosine", sympy.cosh(xs) ** -2),
        ("affine reciprocal square hyperbolic cosine", sympy.cosh(3 * xs - 1) ** -2),
        ("inverse hyperbolic sine", sympy.asinh(xs)),
        ("affine inverse tangent", sympy.atan(2 * xs + 1)),
        ("scaled inverse sine", sympy.asin(xs / 2)),
    ]


def benchmark_batch_integration(repeats: int) -> tuple[float, float]:
    """Compares the Rayon batch rule integrator with serial SymPy integrate."""
    xs = sympy.Symbol("x")
    variable = symrs.Symbol("x")
    integrands = elementary_integrands(xs)
    symrs_integrands = [from_sympy_expr(expr) for _, expr in integrands]
    expected = [sympy.integrate(expr, xs) for _, expr in integrands]
    for (label, _), antiderivative in zip(integrands, expected):
        if antiderivative.has(sympy.Integral):
            raise SystemExit(f"{label}: SymPy reference integral is unevaluated")
    results = symrs.batch_integrate(symrs_integrands, variable, verify="both")
    if len(results) != len(symrs_integrands):
        raise SystemExit("batch integration: result count disagrees")
    for (label, _), result in zip(integrands, results):
        if not result.solved or not result.verified:
            raise SystemExit(f"{label}: {result.stop or result.verification_summary}")
    sympy_time = measure(
        lambda: [sympy.integrate(expr, xs) for _, expr in integrands],
        repeats,
        prepare=clear_cache,
    )
    symrs_time = measure(lambda: symrs.batch_integrate(symrs_integrands, variable), repeats)
    return sympy_time, symrs_time


def matrix_inverse_cases() -> list[tuple[str, sympy.Matrix]]:
    """Returns symbolic square matrices with tractable exact inverses."""
    xs = sympy.Symbol("x")
    return [
        ("2x2 symbolic", sympy.Matrix([[xs, 1], [xs + 1, 1]])),
        ("3x3 tridiagonal", sympy.Matrix([[xs, 1, 0], [1, xs, 1], [0, 1, xs]])),
        ("3x3 rational", sympy.Matrix([[3, 1 / xs, 0], [0, -2, 1], [xs, 0, 4]])),
        ("4x4 companion", sympy.Matrix([
            [xs, 1, 0, 0],
            [0, xs, 1, 0],
            [0, 0, xs, 1],
            [1, 0, 0, xs],
        ])),
    ]


def matrix_rref_cases() -> list[tuple[str, sympy.Matrix]]:
    """Returns symbolic matrices with nontrivial generic reductions."""
    xs = sympy.Symbol("x")
    return [
        ("2x3 rank one", sympy.Matrix([[xs, 1, 1 / xs], [1, 1 / xs, 1 / xs**2]])),
        ("3x3 rank two", sympy.Matrix([[1, 1, 1], [1, 0, 0], [1, 0, 0]])),
        ("3x4 full row rank", sympy.Matrix([
            [xs, 1, 0, 2],
            [1, xs, 1, 3],
            [0, 1, xs, 1],
        ])),
        ("4x4 dependent rows", sympy.Matrix([
            [xs, 1, 0, 2],
            [1, xs, 1, 3],
            [xs + 1, xs + 1, 1, 5],
            [0, 0, 0, 0],
        ])),
    ]


def check_matrix_equal(
    label: str, actual: sympy.Matrix, expected: sympy.Matrix
) -> None:
    """Compares exact rational-function entries by cancellation."""
    if actual.shape != expected.shape:
        raise SystemExit(f"{label}: matrix shape disagrees")
    for row in range(actual.rows):
        for column in range(actual.cols):
            difference = sympy.cancel(actual[row, column] - expected[row, column])
            if difference != 0:
                raise SystemExit(f"{label}: entry ({row}, {column}) disagrees")


def benchmark_matrix_inverse(repeats: int) -> tuple[float, float]:
    """Compares exact symbolic Matrix.inv with SymPy Matrix.inv."""
    cases = matrix_inverse_cases()
    sources = [symrs.Matrix.from_sympy(matrix) for _, matrix in cases]
    expected = [matrix.inv() for _, matrix in cases]
    for (label, _), source, reference in zip(cases, sources, expected):
        check_matrix_equal(label, source.inv().to_sympy(), reference)
    sympy_time = measure(
        lambda: [matrix.inv() for _, matrix in cases],
        repeats,
        inner=4,
        prepare=clear_cache,
    )
    symrs_time = measure(lambda: [source.inv() for source in sources], repeats, inner=4)
    return sympy_time, symrs_time


def benchmark_matrix_rref(repeats: int) -> tuple[float, float]:
    """Compares exact symbolic Matrix.rref with SymPy Matrix.rref."""
    cases = matrix_rref_cases()
    sources = [symrs.Matrix.from_sympy(matrix) for _, matrix in cases]
    references = [matrix.rref() for _, matrix in cases]
    for (label, _), source, (reference, pivots) in zip(cases, sources, references):
        reduced, actual_pivots = source.rref()
        if tuple(actual_pivots) != tuple(pivots):
            raise SystemExit(f"{label}: pivot columns disagree")
        check_matrix_equal(label, reduced.to_sympy(), reference)
    sympy_time = measure(
        lambda: [matrix.rref() for _, matrix in cases],
        repeats,
        inner=4,
        prepare=clear_cache,
    )
    symrs_time = measure(lambda: [source.rref() for source in sources], repeats, inner=4)
    return sympy_time, symrs_time


def benchmark_groups() -> list[tuple[str, str, list[tuple[str, Callable[[int], tuple[float, float]]]]]]:
    """Returns benchmarks grouped into four logical categories."""
    return [
        (
            "algebra",
            "1. Symbolic Algebra & Linear Algebra",
            [
                ("multivariate expansion", benchmark_expansion),
                ("polynomial gcd", benchmark_gcd),
                ("polynomial factorization", benchmark_factor),
                ("multivariate factorization", benchmark_multivariate_factor),
                ("symbolic matrix inverse (4 cases)", benchmark_matrix_inverse),
                ("symbolic matrix rref (4 cases)", benchmark_matrix_rref),
            ],
        ),
        (
            "calculus",
            "2. Calculus & Integration",
            [
                ("symbolic differentiation", benchmark_differentiation),
                ("Taylor series", benchmark_series),
                ("batch integration (64 elementary)", benchmark_batch_integration),
            ],
        ),
        (
            "batch_symbolic",
            "3. Batch Symbolic Transformations (96 exprs, Rayon GIL-free)",
            symbolic_batch_benchmarks(),
        ),
        (
            "numeric",
            "4. Numeric Evaluation (Compiled VM & Batch SIMD)",
            [
                ("compiled evaluation — dict (2000 pts)", benchmark_compiled_evaluation),
                ("compiled evaluation — eval_point (2000 pts)", benchmark_compiled_evaluation_positional),
                *batch_benchmarks(),
            ],
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5, help="timed repetitions per benchmark")
    parser.add_argument(
        "--category",
        choices=("all", "algebra", "calculus", "batch_symbolic", "numeric"),
        default="all",
        help="subset of benchmark categories to execute",
    )
    arguments = parser.parse_args()
    headers = ("benchmark", "SymPy", "symrs", "SymPy / symrs")
    for index, (slug, title, benchmarks) in enumerate(benchmark_groups()):
        if arguments.category != "all" and slug != arguments.category:
            continue
        if index > 0 and arguments.category == "all":
            print()
        print(f"### {title}")
        print()
        print(f"| {headers[0]:<48} | {headers[1]:>11} | {headers[2]:>11} | {headers[3]:>15} |")
        print("|" + "-" * 50 + "|" + "-" * 13 + "|" + "-" * 13 + "|" + "-" * 17 + "|")
        for label, benchmark in benchmarks:
            sympy_time, symrs_time = benchmark(arguments.repeats)
            ratio = sympy_time / symrs_time
            print(
                f"| {label:<48} | {format_seconds(sympy_time):>11} | "
                f"{format_seconds(symrs_time):>11} | {ratio:>14.2f}x |"
            )


if __name__ == "__main__":
    main()