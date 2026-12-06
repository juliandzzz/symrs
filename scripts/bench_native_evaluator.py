#!/usr/bin/env python3
"""Compare native C99 and Rayon IR with Python math and SymPy NumPy."""

from __future__ import annotations

import argparse
import math

import numpy as np
import sympy
from bench_sympy_vs_symrs import format_seconds, measure
from symrs import E, Expression, S


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, default=20_000)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if args.points < 1 or args.repeats < 1:
        parser.error("--points and --repeats must be positive")

    points = np.column_stack((
        np.linspace(0.1, 0.9, args.points), np.linspace(0.2, 1.1, args.points)
    ))
    symrs_x, symrs_y = S("x", "y")
    expressions = [E("sin(x)*cos(y) + exp(x*y)"), E("sin(x)*cos(y) - exp(x*y)")]
    interpreted = Expression.evaluator_multiple(expressions, [symrs_x, symrs_y])
    compiled = interpreted.native_compile()
    x, y = sympy.symbols("x y")
    term = sympy.sin(x) * sympy.cos(y)
    other = sympy.exp(x * y)
    vectorized = sympy.lambdify((x, y), (term + other, term - other), "numpy", cse=True)
    scalar = sympy.lambdify((x, y), (term + other, term - other), "math", cse=True)

    def run_python():
        values = []
        for a, b in points:
            a, b = float(a), float(b)
            shared = math.sin(a) * math.cos(b)
            exponential = math.exp(a * b)
            values.append((shared + exponential, shared - exponential))
        return np.asarray(values)

    def run_sympy_scalar():
        return np.asarray([scalar(float(a), float(b)) for a, b in points])

    def run_sympy():
        return np.column_stack(vectorized(points[:, 0], points[:, 1]))

    def run_native():
        return compiled.evaluate(points)

    def run_rust():
        return interpreted.evaluate(points)

    expected = run_python()
    np.testing.assert_allclose(run_sympy(), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(run_sympy_scalar(), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(run_native(), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(run_rust(), expected, rtol=1e-12, atol=1e-12)
    native_time = measure(run_native, args.repeats)
    print(f"{args.points:,} points, two outputs; compilation excluded")
    print(f"Native C99             {format_seconds(native_time)}")
    baselines = (
        ("Python math", run_python),
        ("SymPy math", run_sympy_scalar),
        ("SymPy NumPy", run_sympy),
        ("Rust IR batch", run_rust),
    )
    for label, runner in baselines:
        elapsed = measure(runner, args.repeats)
        print(f"{label:<22} {format_seconds(elapsed)}; baseline/native = {elapsed / native_time:.2f}x")


if __name__ == "__main__":
    main()
