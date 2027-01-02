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
import math
import statistics
import time
from collections.abc import Callable, Sequence

import sympy
import symrs
from sympy.core.cache import clear_cache

_Benchmark = tuple[str, Callable[[int], tuple[float, float]]]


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
        elapsed = 0.0
        for _ in range(inner):
            if prepare is not None:
                prepare()
            start = time.perf_counter()
            function()
            elapsed += time.perf_counter() - start
        samples.append(elapsed / inner)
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


def check_expanded(actual: sympy.Expr, expected: sympy.Expr, source: sympy.Expr) -> None:
    if not actual.is_Add or actual != expected:
        raise SystemExit(f"expansion of {source}: expected the fully expanded sum")


def check_factored(actual: sympy.Expr, expected: sympy.Expr, source: sympy.Expr) -> None:
    def factor_degrees(expr: sympy.Expr) -> list[int]:
        return sorted(
            int(sympy.total_degree(base))
            for base, power in expr.as_powers_dict().items()
            if base.free_symbols
            for _ in range(int(power))
        )

    degrees = factor_degrees(actual)
    if len(degrees) < 2 or degrees != factor_degrees(expected):
        raise SystemExit(f"factorization of {source}: unexpected factor degrees {degrees}")
    check_equal(actual, expected, f"factorization of {source}")


def check_simplified(actual: sympy.Expr, expected: sympy.Expr, source: sympy.Expr) -> None:
    domain = sympy.Ne(sympy.denom(source), 0)
    guarded = sympy.Piecewise((expected, domain), (sympy.nan, True))
    if actual != guarded:
        raise SystemExit(f"simplification of {source}: expected {guarded}, got {actual}")


def check_numeric(actual: Sequence[float], expected: Sequence[float], label: str) -> None:
    if len(actual) != len(expected):
        raise SystemExit(f"{label}: result lengths disagree")
    for index, (value, reference) in enumerate(zip(actual, expected)):
        deviation = abs(value - reference)
        if not (math.isfinite(value) and math.isfinite(reference) and math.isfinite(deviation)):
            raise SystemExit(f"{label}: non-finite result at point {index}")
        if deviation > 1e-9 * max(1.0, abs(reference)):
            raise SystemExit(f"{label}: results disagree by {deviation:.3e} at point {index}")


def benchmark_expansion(repeats: int) -> tuple[float, float]:
    xs, ys, zs = sympy.symbols("x y z")
    sympy_expression = (xs + ys + zs + 1) ** 9
    symrs_expression = from_sympy_expr(sympy_expression)
    expected = sympy.expand(sympy_expression)
    actual = symrs.to_sympy(symrs_expression.expand())
    check_expanded(actual, expected, sympy_expression)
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
    check_factored(actual, expected, expanded)
    sympy_time = measure(lambda: sympy.factor(expanded), repeats, prepare=clear_cache)
    symrs_time = measure(lambda: symrs_expression.factor(symrs.Symbol("x")), repeats)
    return sympy_time, symrs_time


def benchmark_multivariate_factor(repeats: int) -> tuple[float, float]:
    x, y, z = sympy.symbols("x y z")
    expanded = sympy.expand((x + y + 1)**2 * (x**2 - y + 3) * (2 * x + 3 * y - z + 5))
    expression = from_sympy_expr(expanded)
    check_factored(symrs.to_sympy(expression.factor()), sympy.factor(expanded), expanded)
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


def benchmark_compiled_evaluation(repeats: int, *, positional: bool = False) -> tuple[float, float]:
    xs, ys = sympy.symbols("x y")
    expression = (xs + ys) ** 4 + sympy.sin(xs) * sympy.cos(ys) + sympy.exp(xs * ys)
    symrs_expression = from_sympy_expr(expression)
    compiled = symrs_expression.compile([symrs.Symbol("x"), symrs.Symbol("y")])
    lambda_function = sympy.lambdify((xs, ys), expression, modules="math")
    points = [
        (0.1 + 0.001 * index, -0.2 + 0.001 * index)
        for index in range(2000)
    ]

    def evaluate_sympy() -> list[float]:
        return [float(lambda_function(first, second)) for first, second in points]

    def evaluate_symrs() -> list[float]:
        if positional:
            return [compiled.eval_point(point) for point in points]
        return [compiled.eval_f64({"x": first, "y": second}) for first, second in points]

    label = "compiled positional evaluation" if positional else "compiled dict evaluation"
    check_numeric(evaluate_symrs(), evaluate_sympy(), label)
    return measure(evaluate_sympy, repeats), measure(evaluate_symrs, repeats)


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

    def evaluate_sympy() -> list[float]:
        return [float(lambda_function(*point)) for point in points]

    def evaluate_symrs() -> list[float]:
        return compiled.eval_batch(columns)

    check_numeric(evaluate_symrs(), evaluate_sympy(), label)
    return measure(evaluate_sympy, repeats), measure(evaluate_symrs, repeats)


def batch_benchmarks() -> list[_Benchmark]:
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


def symbolic_batch_benchmarks() -> list[_Benchmark]:
    """Compares bulk Rust transformations with serial SymPy on distinct inputs."""
    x, y = sympy.symbols("x y")
    cx = symrs.Symbol("x")
    shifts = range(1, 97)

    def check_derivative(actual: sympy.Expr, expected: sympy.Expr, source: sympy.Expr) -> None:
        check_equal(actual, expected, f"derivative of {source}")

    cases = [
        ("batch differentiation", [(x**2 + y + sympy.sin(i*x))**3 for i in shifts],
         lambda expr: expr.diff(x), lambda exprs: symrs.batch_diff(exprs, cx), check_derivative),
        ("batch expansion", [(x + i*y + 1)**6 for i in shifts],
         sympy.expand, symrs.batch_expand, check_expanded),
        ("batch simplification", [(x**2 - i*i)/(x-i) for i in shifts],
         sympy.simplify, symrs.batch_simplify, check_simplified),
        ("batch factorization", [sympy.expand((x-i)*(x+i)*(x**2+i*x+1)) for i in shifts],
         sympy.factor, symrs.batch_factor, check_factored),
    ]

    def benchmark(
        label: str, inputs: list[sympy.Expr],
        sympy_transform: Callable[[sympy.Expr], sympy.Expr],
        symrs_transform: Callable[[list[symrs.Expr]], list[symrs.Expr]],
        check: Callable[[sympy.Expr, sympy.Expr, sympy.Expr], None],
    ) -> Callable[[int], tuple[float, float]]:
        symrs_inputs = [from_sympy_expr(expr) for expr in inputs]

        def sympy_batch() -> list[sympy.Expr]:
            return [sympy_transform(expr) for expr in inputs]

        def symrs_batch() -> list[symrs.Expr]:
            return symrs_transform(symrs_inputs)

        expected_values, actual_values = sympy_batch(), symrs_batch()
        if len(expected_values) != len(actual_values):
            raise SystemExit(f"{label}: benchmark result counts disagree")
        for source, expected, actual in zip(inputs, expected_values, actual_values):
            check(symrs.to_sympy(actual), expected, source)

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


def benchmark_batch_integration() -> _Benchmark:
    """Check both sets of primitives independently before timing the two batches."""
    # Both backends use the real branch for odd roots on this chart.
    xs = sympy.Symbol("x", positive=True)
    variable = symrs.Symbol("x", positive=True)
    integrands = elementary_integrands(xs)
    symrs_integrands = [from_sympy_expr(expr) for _, expr in integrands]

    def sympy_batch() -> list[sympy.Expr]:
        return [sympy.integrate(expr, xs) for _, expr in integrands]

    references = sympy_batch()
    results = symrs.batch_integrate(symrs_integrands, variable)
    if len(results) != len(integrands):
        raise SystemExit("batch integration: result count disagrees")

    # This interval avoids every pole and branch cut in the elementary workload.
    points = (sympy.Rational(3, 5), sympy.Rational(3, 4), sympy.Rational(7, 8))
    elementary = 0
    for (label, integrand), reference, result in zip(integrands, references, results):
        if reference.has(sympy.Integral):
            raise SystemExit(f"{label}: SymPy reference integral is unevaluated")
        antiderivative = result.antiderivative
        if antiderivative is None:
            raise SystemExit(f"{label}: {result.unsupported_reason or result.status}")
        elementary += result.status == "elementary"
        expected = [float(integrand.subs(xs, point)) for point in points]
        for backend, primitive in (("SymPy", reference), ("SymRS", symrs.to_sympy(antiderivative))):
            derivative = sympy.diff(primitive, xs)
            actual = [float(derivative.subs(xs, point)) for point in points]
            check_numeric(actual, expected, f"{label}: {backend} derivative")

    def run(repeats: int) -> tuple[float, float]:
        sympy_time = measure(sympy_batch, repeats, prepare=clear_cache)
        symrs_time = measure(lambda: symrs.batch_integrate(symrs_integrands, variable), repeats)
        return sympy_time, symrs_time

    return f"batch integration ({elementary} elementary, {len(results) - elementary} special)", run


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
    """Compares exact symbolic Matrix.inverse with the SymPy inverse."""
    cases = matrix_inverse_cases()
    sources = [symrs.Matrix.from_sympy(matrix) for _, matrix in cases]
    expected = [matrix.inv() for _, matrix in cases]
    for (label, _), source, reference in zip(cases, sources, expected):
        check_matrix_equal(label, source.inverse().to_sympy(), reference)
    sympy_time = measure(
        lambda: [matrix.inv() for _, matrix in cases],
        repeats,
        inner=4,
        prepare=clear_cache,
    )
    symrs_time = measure(lambda: [source.inverse() for source in sources], repeats, inner=4)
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


def benchmark_groups() -> dict[str, tuple[str, Callable[[], list[_Benchmark]]]]:
    """Defer input construction and verification until a category is selected."""
    return {
        "algebra": (
            "1. Symbolic Algebra & Linear Algebra",
            lambda: [
                ("multivariate expansion", benchmark_expansion),
                ("polynomial gcd", benchmark_gcd),
                ("polynomial factorization", benchmark_factor),
                ("multivariate factorization", benchmark_multivariate_factor),
                ("symbolic matrix inverse (4 cases)", benchmark_matrix_inverse),
                ("symbolic matrix rref (4 cases)", benchmark_matrix_rref),
            ],
        ),
        "calculus": (
            "2. Calculus & Integration",
            lambda: [
                ("symbolic differentiation", benchmark_differentiation),
                ("Taylor series", benchmark_series),
                benchmark_batch_integration(),
            ],
        ),
        "batch_symbolic": (
            "3. Batch Symbolic Transformations (96 exprs, Rayon GIL-free)",
            symbolic_batch_benchmarks,
        ),
        "numeric": (
            "4. Numeric Evaluation (Compiled VM & Batch SIMD)",
            lambda: [
                ("compiled evaluation — dict (2000 pts)", benchmark_compiled_evaluation),
                (
                    "compiled evaluation — eval_point (2000 pts)",
                    lambda repeats: benchmark_compiled_evaluation(repeats, positional=True),
                ),
                *batch_benchmarks(),
            ],
        ),
    }


def main() -> None:
    groups = benchmark_groups()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5, help="timed repetitions per benchmark")
    parser.add_argument(
        "--category",
        choices=("all", *groups),
        default="all",
        help="subset of benchmark categories to execute",
    )
    arguments = parser.parse_args()
    headers = ("benchmark", "SymPy", "symrs", "SymPy / symrs")
    selected = groups if arguments.category == "all" else [arguments.category]
    for index, slug in enumerate(selected):
        title, build = groups[slug]
        if index:
            print()
        print(f"### {title}")
        print()
        print(f"| {headers[0]:<48} | {headers[1]:>11} | {headers[2]:>11} | {headers[3]:>15} |")
        print("|" + "-" * 50 + "|" + "-" * 13 + "|" + "-" * 13 + "|" + "-" * 17 + "|")
        for label, benchmark in build():
            sympy_time, symrs_time = benchmark(arguments.repeats)
            ratio = sympy_time / symrs_time
            print(
                f"| {label:<48} | {format_seconds(sympy_time):>11} | "
                f"{format_seconds(symrs_time):>11} | {ratio:>14.2f}x |"
            )


if __name__ == "__main__":
    main()