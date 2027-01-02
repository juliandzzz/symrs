#!/usr/bin/env python3
"""Scaling cliffs for symrs, SymPy, NumPy and optional python-flint and Z3.

    python scripts/bench_stress_suite.py --category solver
    python scripts/bench_stress_suite.py --heavy --timeout-sec 120 --json results.json
    python scripts/bench_stress_suite.py --category eval --expr-file amplitude.txt

One warm-up, then an odd number of wall-clock samples. Construction, cache
clearing and independent checks are outside the timer. A watchdog bounds each
call (including warm-up) and each setup/check phase in a separate process.
On timeout the remaining dependent steps of that job are omitted. Increase
the limit for large C99 compilations. Run on an otherwise idle machine.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing as mp
import os
import platform
import random
import shutil
import signal
import statistics
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import cache, partial
from importlib import import_module
from importlib.util import find_spec
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Literal, TypeVar

import numpy as np
import sympy
import symrs
from sympy.core.cache import clear_cache
from symrs import E, Eq, Evaluator, Symbol, exists, forall, hep, symbols
from symrs.interop import export_smtlib2
from symrs.verify import smt_solve

T = TypeVar("T")
SEED = 1729


@dataclass(frozen=True)
class Result:
    category: str
    workload: str
    engine: str
    seconds: float | None
    status: str
    bytes_processed: int | None = None


@dataclass
class Bench:
    pipe: Connection
    repeats: int

    def phase(self, workload: str, engine: str) -> None:
        self.pipe.send((workload, engine, None, None))

    def skip(self, workload: str, engine: str, reason: str = "not installed") -> None:
        self.pipe.send((workload, engine, f"SKIP ({reason})", None))

    def measure(
        self,
        workload: str,
        engine: str,
        call: Callable[[], T],
        check: Callable[[T], bool],
        *,
        bytes_processed: int | None = None,
    ) -> T:
        def sample() -> tuple[float, T]:
            self.phase(workload, engine)
            if engine == "SymPy":
                clear_cache()
            start = time.perf_counter()
            value = call()
            return time.perf_counter() - start, value

        sample()  # warm-up
        samples = []
        for _ in range(self.repeats):
            # Tuple assignment releases the previous result only after the clock stops.
            elapsed, value = sample()
            samples.append(elapsed)
        self.phase(f"{workload} (check)", engine)
        if not check(value):
            raise AssertionError(f"{workload} ({engine}): incorrect result")
        self.pipe.send((workload, engine, statistics.median(samples), bytes_processed))
        return value


Job = Callable[[Bench], None]


def worker(pipe: Connection, directory: str, repeats: int, job: Job) -> None:
    if os.name == "posix":
        os.setsid()
    tempfile.tempdir = directory
    with pipe:
        job(Bench(pipe, repeats))


def run_job(category: str, job: Job, repeats: int, timeout: float) -> Iterator[Result]:
    """A Python signal handler cannot interrupt a native call that holds the GIL."""
    context = mp.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    with receive, tempfile.TemporaryDirectory() as directory:
        process = context.Process(target=worker, args=(send, directory, repeats, job))
        process.start()
        send.close()
        workload, engine = "worker startup", "Python"
        try:
            while receive.poll(max(15, timeout) if workload == "worker startup" else timeout):
                try:
                    workload, engine, value, size = receive.recv()
                except EOFError:
                    process.join(timeout)
                    if process.exitcode != 0:
                        raise RuntimeError(
                            f"{workload} ({engine}): exit {process.exitcode}"
                        ) from None
                    return
                if isinstance(value, float):
                    yield Result(category, workload, engine, value, "ok", size)
                elif isinstance(value, str):
                    yield Result(category, workload, engine, None, value)
            yield Result(category, workload, engine, None, f"TIMEOUT (>{timeout:g}s)")
        finally:
            if process.is_alive():
                # A native compilation may also have spawned a compiler driver.
                pid = process.pid
                if os.name == "posix" and pid is not None and os.getpgid(pid) == pid:
                    os.killpg(pid, signal.SIGKILL)
                else:
                    process.kill()
                process.join()
            process.close()


def close(actual: Any, expected: Any) -> bool:
    values, reference = np.asarray(actual), np.asarray(expected)
    if values.shape != reference.shape or not np.isfinite(reference).all():
        return False
    np.testing.assert_allclose(values, reference, rtol=1e-10, atol=1e-12, equal_nan=False)
    return True


def rational(bench: Bench, degree: int, engine: str, stage: str) -> None:
    label = f"6-var d={degree} {stage}"
    bench.phase(label, engine)
    names = "a b c d f g"
    is_sp = engine == "SymPy"
    variables = sympy.symbols(names) if is_sp else symbols(names)

    def parts(values):
        a, *rest = values
        return [(k * a + sum(rest)) ** degree + k + 2 for k in range(1, 5)]

    p, q, r, s = parts(variables)
    rng = random.Random(SEED)
    point = [Fraction(rng.randrange(1, 10), 13) for _ in variables]
    u, v, w, z = parts(point)
    bindings = dict(zip(variables, point))

    def agrees(expr, expected):
        actual = float(expr.evalf(subs=bindings)) if is_sp else expr.subs(bindings).eval_f64({})
        return close(actual, float(expected))

    if stage != "polynomial":
        expr = p / q - r / s
        call = partial(getattr(sympy, stage), expr) if is_sp else getattr(expr, stage)
        bench.measure(label, engine, call, lambda out: agrees(out, u / v - w / z))
        return

    def convert(expr):
        return sympy.Poly(expr, *variables) if is_sp else expr.to_polynomial(variables)

    def as_expr(poly):
        return poly.as_expr() if is_sp else poly.to_expr()

    prefix = f"6-var d={degree}"
    left = bench.measure(
        f"{prefix} to_polynomial", engine, lambda: convert(p), lambda out: agrees(as_expr(out), u)
    )
    bench.phase(f"{prefix} mul setup", engine)
    right = convert(s)
    product = bench.measure(
        f"{prefix} mul", engine, lambda: left * right, lambda out: agrees(as_expr(out), u * z)
    )
    bench.measure(
        f"{prefix} to_expr", engine, lambda: as_expr(product), lambda out: agrees(out, u * z)
    )


def gcd_division(bench: Bench, engine: str) -> None:
    label = "5-var gcd (degree 8, 8)"
    bench.phase(label, engine)
    names = "a b c d e"
    if engine == "python-flint":
        if find_spec("flint") is None:
            bench.skip(label, engine)
            return
        ring = import_module("flint").fmpz_mpoly_ctx.get(tuple(names.split()))
        xs = ring.gens()
    elif engine == "SymPy":
        xs = sympy.symbols(names)
    else:
        xs = symbols(names)

    def poly(k: int):
        expr: Any = (1 + sum((1 + i * k) * x for i, x in enumerate(xs))) ** 4 + k
        if engine == "symrs":
            return expr.to_polynomial(xs)
        if engine == "SymPy":
            return sympy.Poly(expr, *xs)
        return expr

    g, a, b = map(poly, (1, 2, 3))
    left, right = g * a, g * b
    bench.measure(label, engine, lambda: left.gcd(right), lambda out: out == g)
    if engine != "python-flint":
        bench.phase("5-var exact division setup", engine)
        dividend = left * right
        divide = dividend.exquo if engine == "SymPy" else dividend.div_exact
        bench.measure(
            "5-var exact division (degree 16 / 8)",
            engine,
            lambda: divide(right),
            lambda out: out == left,
        )


def factor(bench: Bench) -> None:
    label = "4-var factor (4 factors)"
    bench.phase(label, "symrs")
    x, y, z, t = sympy.symbols("x y z t")
    factored = (x + y + 1) ** 2 * (x**2 - y + 3) * (2 * x + 3 * y - z + 5) * (x + t + 1)
    expanded = sympy.expand(factored)
    source = E(str(expanded))

    def check(value):
        degrees = sorted(sympy.total_degree(f) for f in value.as_powers_dict() if f.free_symbols)
        return degrees == [1, 1, 1, 2] and sympy.expand(value) == expanded

    bench.measure(label, "symrs", source.factor, lambda out: check(symrs.to_sympy(out)))
    bench.measure(label, "SymPy", lambda: sympy.factor(expanded), check)


def groebner(bench: Bench, system: str) -> None:
    label = f"{system} Grevlex over QQ"
    bench.phase(label, "symrs")
    if system == "Cyclic-5":
        xs = sympy.symbols("x0:5")
        equations = [sum(math.prod((xs * 2)[j : j + k]) for j in range(5)) for k in range(1, 5)]
        equations.append(math.prod(xs) - 1)
    else:
        xs = sympy.symbols("x0:6")
        equations = [xs[0] + 2 * sum(xs[1:]) - 1]
        equations.extend(
            sum(xs[abs(j)] * xs[abs(k - j)] for j in range(k - 5, 6)) - xs[k] for k in range(5)
        )
    variables = [Symbol(str(x)) for x in xs]
    source = [E(str(eq)) for eq in equations]

    def check(basis):
        polys = [symrs.to_sympy(p) for p in basis]
        return len(polys) == (20 if system == "Cyclic-5" else 22) and all(
            sympy.reduced(eq, polys, *xs, order="grevlex", domain=sympy.QQ)[1] == 0
            for eq in equations
        )

    actual = bench.measure(
        label, "symrs", lambda: symrs.groebner(source, variables, order="grevlex"), check
    )
    expected = {symrs.to_sympy(p) for p in actual}
    bench.measure(
        label,
        "SymPy",
        lambda: sympy.groebner(equations, *xs, order="grevlex", domain=sympy.QQ),
        lambda out: set(out) == expected,
    )


def sparse_polynomial(heavy: bool):
    """Disjoint monomial supports guarantee 25k/100k distinct degree-ten terms.

    Keep the coefficient matrix as an independent NumPy oracle: x_left^T C x_right.
    Neither the parser nor the compiler sees this factorization.
    """
    rng = random.Random(SEED)
    names = [f"x{i}" for i in range(16)]

    def support(offset: int, count: int):
        candidates = list(itertools.combinations_with_replacement(range(offset, offset + 8), 5))
        return rng.sample(candidates, count)

    left, right = support(0, 250), support(8, 400 if heavy else 100)
    coefficients = np.random.default_rng(SEED).integers(1, 100, size=(len(left), len(right)))

    def monomial(indices):
        return "*".join(names[i] for i in indices)

    lhs, rhs = list(map(monomial, left)), list(map(monomial, right))
    text = "+".join(
        f"{coefficients[i, j]}*{a}*{b}" for i, a in enumerate(lhs) for j, b in enumerate(rhs)
    )

    def direct(points):
        def values(support):
            return np.column_stack([math.prod(points[:, i] for i in term) for term in support])

        return np.sum((values(left) @ coefficients) * values(right), axis=1)

    return text, [Symbol(name) for name in names], direct


def evaluate_polynomial(bench: Bench, heavy: bool, path: Path | None) -> None:
    label = path.name if path else ("100k terms" if heavy else "25k terms")
    bench.phase(f"{label} setup", "symrs")
    if path is None:
        text, xs, direct = sparse_polynomial(heavy)
    else:
        text = path.read_text(encoding="utf-8").strip()
        # Never pass file contents to an eval-based parser or code generator.
        source = E(text)
        xs = sorted(source.free_symbols(), key=str)
        if not xs:
            raise ValueError("amplitude must have at least one free variable")

        def direct(points):
            # Exact dyadic substitution avoids the scalar evaluator's guard-node limit.
            return np.array(
                [
                    source.subs({x: Fraction(float(v)) for x, v in zip(xs, row)}).eval_f64({})
                    for row in points
                ]
            )

    rng = np.random.default_rng(SEED)
    points = rng.uniform(0.1, 0.9, (10_000, len(xs)))
    if path is not None:
        points[0] = rng.integers(10_000, 60_000, len(xs)) / 65_536
    probe = points[::625]
    expected = direct(probe) if path is None else direct(probe[:1])
    expr = bench.measure(
        f"{label} parse",
        "symrs",
        lambda: E(text),
        lambda e: close(e.compile(xs).eval_point(probe[0]), expected[0]),
        bytes_processed=len(text.encode()),
    )
    program = bench.measure(
        f"{label} compile",
        "OptimizedProgram",
        lambda: expr.compile(xs),
        lambda p: close(p.eval_rows(probe[: len(expected)]), expected),
    )
    bench.measure(
        f"{label} 1 pt",
        "OptimizedProgram",
        lambda: program.eval_point(points[0]),
        lambda y: close(y, expected[0]),
    )
    if path is None:
        reference = bench.measure(
            f"{label} 10k pts",
            "NumPy (matrix form)",
            lambda: direct(points),
            lambda y: close(y[::625], expected),
        )
    else:
        # Check the first row exactly and compare every batch row to the VM.
        bench.phase(f"{label} 10k pts reference", "OptimizedProgram")
        reference = np.asarray(program.eval_rows(points))
        expected = reference[::625]
    bench.measure(
        f"{label} 10k pts",
        "OptimizedProgram",
        lambda: program.eval_rows(points),
        lambda y: close(y, reference),
    )
    evaluator = bench.measure(
        f"{label} Evaluator",
        "symrs",
        lambda: Evaluator([expr], xs),
        lambda ev: close(ev.evaluate(probe), expected[:, None]),
    )
    bench.measure(
        f"{label} real 16 pts",
        "Evaluator",
        lambda: evaluator.evaluate(probe),
        lambda y: close(y, expected[:, None]),
    )
    bench.measure(
        f"{label} 10k pts",
        "Evaluator",
        lambda: evaluator.evaluate(points),
        lambda y: close(y, reference[:, None]),
    )
    complex_points = probe.astype(np.complex128)
    if path is None:
        complex_points += 0.01j * rng.random(probe.shape)
        expected = direct(complex_points)
    bench.measure(
        f"{label} complex 16 pts",
        "Evaluator",
        lambda: evaluator.evaluate(complex_points, mode="complex"),
        lambda y: close(y, expected[:, None]),
    )
    native_label = f"{label} native_compile -O1"
    try:
        native = bench.measure(
            native_label,
            "NativeEvaluator",
            lambda: evaluator.native_compile(opt_level=1),
            lambda n: close(n.evaluate(points[:1]), reference[:1, None]),
        )
    except ValueError as exc:
        if path is None or "does not support source domain condition" not in str(exc):
            raise
        bench.skip(native_label, "NativeEvaluator", "unsupported domain condition")
        return
    bench.measure(
        f"{label} 1 pt",
        "NativeEvaluator",
        lambda: native.evaluate(points[:1]),
        lambda y: close(y, reference[:1, None]),
    )
    bench.measure(
        f"{label} 10k pts",
        "NativeEvaluator",
        lambda: native.evaluate(points),
        lambda y: close(y, reference[:, None]),
    )


def transcendental(bench: Bench, mode: Literal["real", "complex"]) -> None:
    label = f"shared CSE 20k x 4 ({mode})"
    bench.phase(label, "symrs")
    points = np.random.default_rng(SEED).uniform(0.1, 0.9, (20_000, 2))
    if mode == "complex":
        points = points + 0.1j * points[:, ::-1]

    def outputs(lib, x, y):
        u = lib.sin(x) * lib.cos(y)
        v = lib.exp(x * y)
        return [u + v, u - v, u * v, lib.sin(u + v) + v]

    expected = np.column_stack(outputs(np, *points.T))
    x, y = symbols("x y")
    evaluator = Evaluator(outputs(symrs, x, y), [x, y])
    bench.measure(
        label,
        "Evaluator",
        lambda: evaluator.evaluate(points, mode=mode),
        lambda y: close(y, expected),
    )
    a, b = sympy.symbols("x y")
    clear_cache()
    vectorized = sympy.lambdify((a, b), outputs(sympy, a, b), "numpy", cse=True)
    bench.measure(
        label,
        "SymPy + NumPy",
        lambda: np.column_stack(vectorized(*points.T)),
        lambda y: close(y, expected),
    )
    bench.phase(f"{label} native_compile", "NativeEvaluator")
    native = evaluator.native_compile(opt_level=1, mode=mode)
    bench.measure(
        label, "NativeEvaluator", lambda: native.evaluate(points), lambda y: close(y, expected)
    )


def dag_reference(x: float) -> tuple[float, float]:
    slope = 1.0
    for _ in range(28):
        slope *= math.cos(x) + 2 * x
        x = math.sin(x) + x**2
    return x, slope


def sympy_point(expr, x, point):
    # evalf and string conversion can traverse the 2**28-leaf unfolded tree.
    @cache
    def visit(node):
        if node == x:
            return point
        if node.is_Number:
            return float(node)
        fn = {
            sympy.Add: sum,
            sympy.Mul: math.prod,
            sympy.Pow: lambda args: pow(*args),
            sympy.sin: lambda args: math.sin(*args),
            sympy.cos: lambda args: math.cos(*args),
        }
        return fn[node.func]([visit(arg) for arg in node.args])

    return visit(expr)


def shared_dag(bench: Bench, engine: str, operation: str) -> None:
    label = f"28-layer DAG {operation}"
    bench.phase(label, engine)
    is_sp = engine == "SymPy"
    x, y = sympy.symbols("x y") if is_sp else symbols("x y")
    expr: Any = x
    # Substituting into a one-node template bypasses recursive simplification in sin.
    sine = symrs.sin(Symbol("x"))
    for _ in range(28):
        term = sympy.sin(expr, evaluate=False) if is_sp else sine.subs(x, expr)
        expr = term + expr**2
    point = 0.01
    expected, slope = dag_reference(point)

    def evaluate(value, variable):
        if is_sp:
            return sympy_point(value, variable, point)
        return value.compile([variable]).eval_point([point])

    if operation == "diff":
        bench.measure(label, engine, lambda: expr.diff(x), lambda v: close(evaluate(v, x), slope))
    elif operation == "subs":
        bench.measure(
            label, engine, lambda: expr.subs(x, y), lambda v: close(evaluate(v, y), expected)
        )
    else:

        def compile_dag():
            if is_sp:
                return sympy.lambdify(x, expr, "math", cse=True, docstring_limit=0)
            return expr.compile([x])

        def call(program):
            return program(point) if is_sp else program.eval_point([point])

        compiled = bench.measure(label, engine, compile_dag, lambda p: close(call(p), expected))
        bench.measure(
            "28-layer DAG eval_point",
            "SymPy lambdify" if is_sp else engine,
            lambda: call(compiled),
            lambda y: close(y, expected),
        )


def text_io(bench: Bench, path: Path | None) -> None:
    bench.phase("polynomial text setup", "symrs")
    if path is None:
        text, _, _ = sparse_polynomial(True)
        text = text[:2_000_000].rsplit("+", 1)[0]
    else:
        text = path.read_text(encoding="utf-8").strip()
    size = len(text.encode())
    expr = bench.measure(
        f"parse ({size:,} bytes)",
        "symrs",
        lambda: E(text),
        lambda e: E(str(e.without_conditions())).without_conditions() == e.without_conditions(),
        bytes_processed=size,
    )
    bare = expr.without_conditions()
    length = len(str(bare).encode())
    bench.measure(
        f"str ({length:,} bytes)",
        "symrs",
        lambda: str(bare),
        lambda s: E(s).without_conditions() == bare,
        bytes_processed=length,
    )


def z3_check(bench: Bench, label: str, query: str, expected: str) -> None:
    binary = shutil.which("z3")
    if binary:

        def solve():
            result = subprocess.run(
                [binary, "-in", "-smt2"], input=query, text=True, capture_output=True, check=True
            )
            return result.stdout.strip()

        engine = "Z3 CLI (incl. startup)"
    elif find_spec("z3") is not None:
        z3 = import_module("z3")

        def solve():
            solver = z3.Solver()
            solver.from_string(query)
            return str(solver.check())

        engine = "Z3 Python"
    else:
        bench.skip(label, "Z3")
        return
    bench.measure(label, engine, solve, lambda verdict: verdict == expected)


def nra(bench: Bench, expected: str) -> None:
    label = f"SMT-NRA {expected}"
    bench.phase(label, "symrs")
    x, y, z, w = symbols("x y z w")
    if expected == "sat":
        # Unique positive root and three dependent exact coordinates.
        body = Eq(x**2, 2) & (x > 0) & Eq(y, x**2) & Eq(z, y**2) & Eq(w, z**2)
    else:
        # Cauchy-Schwarz excludes points strictly beyond the tangent plane.
        body = (x**2 + y**2 + z**2 <= 3) & (x + y + z > 3)
    result = bench.measure(label, "symrs", lambda: smt_solve(body), lambda r: r.status == expected)
    pins = []
    if expected == "sat":
        model = result.model
        if model is None or not model.satisfies(body):
            raise AssertionError("invalid exact NRA witness")
        for variable in (x, y, z, w):
            value = model.real(variable)
            if value is None:
                raise AssertionError(f"missing witness for {variable}")
            value.verify_certificate()
            (t,) = value.polynomial.free_symbols()
            low, high = value.isolating_interval
            pins.append(
                Eq(value.polynomial.subs(t, variable), 0) & (variable > low) & (variable < high)
            )
    z3_check(bench, label, export_smtlib2([body]), expected)
    if pins:
        z3_check(bench, "SMT-NRA exact model replay", export_smtlib2([body, *pins]), "sat")


def quantified(bench: Bench) -> None:
    label = "real QE: two nested cube roots"
    bench.phase(label, "symrs")
    x, y, z = symbols("x y z")
    body = Eq(y**3, x) & Eq(z**3, y)
    sentence = forall(x, exists(y, exists(z, body)))
    bench.measure(label, "symrs", sentence.decide, lambda result: result.is_true)
    # Export just the quantifier-free matrix; the prefix binds all three variables.
    (assertion,) = (
        line for line in export_smtlib2([body]).splitlines() if line.startswith("(assert ")
    )
    term = assertion.removeprefix("(assert ").removesuffix(")")
    query = (
        "(set-logic NRA)\n(assert (forall ((x Real)) "
        f"(exists ((y Real) (z Real)) {term})))\n(check-sat)\n"
    )
    z3_check(bench, label, query, "sat")


def laporta(bench: Bench, topology: str) -> None:
    label = f"two-loop {topology} Laporta"
    bench.phase(label, "symrs")
    s, m = Fraction(7, 5), Fraction(2, 3)
    d = Symbol("d")
    if topology == "sunrise":
        family = hep.IntegralFamily.massless_sunrise(s)
        master = (1, 1, 1, 0, 0)
        r_max, s_max = 2, 1
        expected = -(d - 3) * (3 * d - 8) / ((d - 4) * s)
    else:
        family = hep.IntegralFamily.massive_kite(s, m)
        master = (1, 1, 1, 1, 1)
        r_max, s_max = 1, 0
        expected = (s - 3 * m) * (d - 4) / (2 * m * (s - 2 * m))
    dotted = (2, *master[1:])

    def reduce(modular: bool):
        return family.reduce([master, dotted], r_max=r_max, s_max=s_max, modular=modular)

    def check(result):
        return (
            set(result) == {master, dotted}
            and result[master] == {master: E(1)}
            and (result[dotted][master] - expected).cancel().without_conditions().is_zero()
        )

    direct = bench.measure(label, "symrs direct", lambda: reduce(False), check)

    def matches(result):
        return check(result) and all(
            row.keys() == result[target].keys()
            and all(
                (value - result[target][key]).cancel().without_conditions().is_zero()
                for key, value in row.items()
            )
            for target, row in direct.items()
        )

    bench.measure(label, "symrs modular", lambda: reduce(True), matches)


CATEGORIES = ("algebra", "eval", "dag", "solver", "hep")


def jobs(category: str, heavy: bool, path: Path | None) -> Iterator[Job]:
    if category == "algebra":
        for stage in ("polynomial", "cancel", "together"):
            for engine in ("symrs", "SymPy"):
                yield partial(rational, degree=14 if heavy else 10, engine=engine, stage=stage)
        for engine in ("symrs", "SymPy", "python-flint"):
            yield partial(gcd_division, engine=engine)
        yield factor
        for system in ("Cyclic-5", "Katsura-5"):
            yield partial(groebner, system=system)
    elif category == "eval":
        yield partial(evaluate_polynomial, heavy=heavy, path=path)
        yield partial(transcendental, mode="real")
        yield partial(transcendental, mode="complex")
    elif category == "dag":
        for operation in ("diff", "subs", "compile"):
            for engine in ("symrs", "SymPy"):
                yield partial(shared_dag, engine=engine, operation=operation)
        yield partial(text_io, path=path)
    elif category == "solver":
        yield partial(nra, expected="sat")
        yield partial(nra, expected="unsat")
        yield quantified
    else:
        for topology in ("sunrise", "kite"):
            yield partial(laporta, topology=topology)


def format_seconds(seconds: float) -> str:
    if seconds < 1e-3:
        return f"{seconds * 1e6:.1f} us"
    if seconds < 1.0:
        return f"{seconds * 1e3:.2f} ms"
    return f"{seconds:.3f} s"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--category", choices=("all", *CATEGORIES), default="all")
    parser.add_argument("--repeats", type=int, default=3, help="positive odd sample count")
    parser.add_argument("--timeout-sec", type=float, default=15, help="wall limit per call/phase")
    parser.add_argument("--heavy", action="store_true", help="degree 14 and 100k sparse terms")
    parser.add_argument(
        "--expr-file", type=Path, help="replace synthetic eval/parse input with UTF-8 SymRS text"
    )
    parser.add_argument("--json", type=Path, help="also write raw median seconds and run metadata")
    args = parser.parse_args()
    if args.repeats < 1 or args.repeats % 2 == 0:
        parser.error("--repeats must be a positive odd integer")
    if not math.isfinite(args.timeout_sec) or args.timeout_sec <= 0:
        parser.error("--timeout-sec must be positive and finite")
    if args.expr_file is not None:
        if args.category not in ("eval", "dag", "all") or not args.expr_file.is_file():
            parser.error("--expr-file requires a readable file and category eval, dag or all")
        if args.json and args.json.resolve() == args.expr_file.resolve():
            parser.error("--json must not overwrite --expr-file")
    selected = CATEGORIES if args.category == "all" else (args.category,)
    rows = []
    print(f"Median of {args.repeats} samples after warm-up; {args.timeout_sec:g}s phase limit.\n")
    print("| Category | Workload | Engine | Median |")
    print("|---|---|---|---:|", flush=True)
    for category in selected:
        for job in jobs(category, args.heavy, args.expr_file):
            for result in run_job(category, job, args.repeats, args.timeout_sec):
                rows.append(asdict(result))
                timing = result.status if result.seconds is None else format_seconds(result.seconds)
                if result.bytes_processed and result.seconds:
                    timing += f" ({result.bytes_processed / result.seconds / 1e6:.1f} MB/s)"
                name = result.workload.replace("|", "\\|").replace("\n", " ")
                print(f"| {category} | {name} | {result.engine} | {timing} |", flush=True)
    if args.json:
        report = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "symrs": symrs.__version__,
            "sympy": sympy.__version__,
            "numpy": np.__version__,
            "seed": SEED,
            "options": vars(args),
            "results": rows,
        }
        args.json.write_text(
            json.dumps(report, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
