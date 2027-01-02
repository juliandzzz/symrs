#!/usr/bin/env python3
"""Run fixed-seed, real-domain differential checks against SymPy and mpmath.

Run with the development environment and a built SymRS extension:
    uv run --no-sync python scripts/diff_sympy_vs_symrs.py --fail-on-wrong

Only concrete disagreements fail the optional gate; unsupported operations and
undecidable evaluations are reported separately. Oracle failures stop the run.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Literal, TypeVar, Union

import mpmath as mp
import sympy as sp
import symrs as sr
from symrs.ntheory import resultant

T = TypeVar("T")
Outcome = Literal["PASS", "WRONG", "GAP_SEAM"]
Number = Union[mp.mpf, mp.mpc]
NumericFunction = Callable[..., Number]
Suite = Callable[[random.Random], Iterable["Result"]]
Direction = Literal["both", "+", "-"]
X, Y = sp.symbols("x y")
DIGITS = 65
HIGH_PRECISION_TOL = "2e-35"
BINARY64_TOL = "3e-11"


@dataclass(frozen=True)
class Result:
    suite: str
    case: str
    expression: str
    status: Outcome
    detail: str = ""


class Wrong(AssertionError):
    """The returned answer disagreed with the reference."""


class Gap(Exception):
    """The API did not supply a checkable answer."""


def main() -> int:
    suites: dict[str, Suite] = {
        "integrate": integration_suite,
        "simplify": simplify_suite,
        "algebra_seams": algebra_seams_suite,
        "diff": differentiation_suite,
        "limit": limit_suite,
        "series": series_suite,
        "solve": solve_suite,
        "special": special_suite,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--suite", choices=("all", *suites), default="all")
    parser.add_argument("--json-out", type=Path, help="write a machine-readable report")
    parser.add_argument("--fail-on-wrong", action="store_true")
    args = parser.parse_args()
    selected = suites if args.suite == "all" else {args.suite: suites[args.suite]}
    results: list[Result] = []
    with mp.workdps(DIGITS):
        for name, run in selected.items():
            results.extend(run(random.Random(f"{args.seed}:{name}")))
    counts = Counter(result.status for result in results)
    summary = {status: counts[status] for status in ("PASS", "WRONG", "GAP_SEAM")}
    for result in results:
        detail = f" — {result.detail}" if result.detail else ""
        print(f"{result.status:8} {result.suite}/{result.case}: {result.expression}{detail}")
    print(
        f"seed={args.seed} suite={args.suite}: " + ", ".join(f"{k}={v}" for k, v in summary.items())
    )
    if args.json_out is not None:
        report = {
            "seed": args.seed,
            "suite": args.suite,
            "precision_digits": DIGITS,
            "counts": summary,
            "results": [asdict(result) for result in results],
        }
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return int(args.fail_on_wrong and counts["WRONG"] > 0)


def record(suite: str, name: str, expr: object, check: Callable[[], None]) -> Result:
    try:
        check()
    except Wrong as exc:
        return Result(suite, name, str(expr), "WRONG", str(exc))
    except Gap as exc:
        return Result(suite, name, str(expr), "GAP_SEAM", str(exc))
    return Result(suite, name, str(expr), "PASS")


def candidate(operation: Callable[[], T], *, primitive_point: Fraction | None = None) -> T:
    try:
        return operation()
    except (NotImplementedError, ValueError) as exc:
        if primitive_point is not None and str(exc).startswith(
            (
                "source domain condition is false:",
                "real evaluation produced a nonzero imaginary component",
            )
        ):
            raise Wrong(
                f"returned primitive is not real/defined at x={primitive_point}: {exc}"
            ) from exc
        raise Gap(f"{type(exc).__name__}: {exc}") from exc


def symrs_expr(expr: sp.Expr) -> sr.Expr:
    converted = candidate(lambda: sr.from_sympy(expr))
    if not isinstance(converted, sr.Expr):
        raise Gap(
            f"expected finite expression from the SymPy bridge, got {type(converted).__name__}"
        )
    return converted


def numeric_function(expr: sp.Expr, variables: Sequence[sp.Symbol] = (X,)) -> NumericFunction:
    return sp.lambdify(variables, expr, modules="mpmath", docstring_limit=0)


def candidate_function(expr: sp.Expr) -> NumericFunction:
    evaluate = numeric_function(expr)

    def checked(*points: Number) -> Number:
        try:
            return evaluate(*points)
        except ZeroDivisionError as exc:
            raise Wrong(f"returned expression {expr} has a pole at {points}") from exc
        except NameError as exc:
            raise Gap(f"no mpmath translation for candidate {expr}: {exc}") from exc

    return checked


def number(expr: sp.Expr, *, from_candidate: bool = False) -> Number:
    if expr in (sp.oo, -sp.oo):
        return mp.inf if expr == sp.oo else -mp.inf
    if expr in (sp.nan, sp.zoo):
        return mp.nan
    real, imag = expr.evalf(DIGITS).as_real_imag()
    try:
        re, im = mp.mpf(str(real)), mp.mpf(str(imag))
    except ValueError as exc:
        if from_candidate:
            raise Gap(f"no numeric translation for candidate {expr}") from exc
        raise
    return mp.mpc(re, im) if im else re


def fraction_value(value: Fraction) -> Number:
    return mp.mpf(value.numerator) / value.denominator


def agree(actual: Number, expected: Number, tol: str = HIGH_PRECISION_TOL) -> bool:
    if not mp.isfinite(actual) or not mp.isfinite(expected):
        return mp.isinf(actual) and actual == expected
    return abs(actual - expected) <= mp.mpf(tol) * max(1, abs(expected))


def compare(actual: Number, expected: Number, where: str, tol: str = HIGH_PRECISION_TOL) -> None:
    if not agree(actual, expected, tol):
        raise Wrong(f"{where}: got {mp.nstr(actual, 18)}, expected {mp.nstr(expected, 18)}")


def check_oracles(first: Number, second: Number, where: str, tol: str = HIGH_PRECISION_TOL) -> None:
    if not agree(first, second, tol):
        raise AssertionError(f"reference disagreement for {where}: {first} vs {second}")


def sample_points(a: Fraction, b: Fraction) -> tuple[Fraction, ...]:
    return tuple(a + (b - a) * Fraction(i, 8) for i in (1, 3, 5, 7))


def integration_suite(rng: random.Random) -> Iterable[Result]:
    for name, expr, a, b in integral_cases(rng):
        a, b = Fraction(a), Fraction(b)
        label = f"{expr} on [{a}, {b}]"
        reference = numeric_function(expr)
        area = mp.quad(reference, [fraction_value(a), fraction_value(b)])
        exact = sp.integrate(
            expr,
            (X, sp.Rational(a.numerator, a.denominator), sp.Rational(b.numerator, b.denominator)),
        )
        check_oracles(area, number(exact), label)
        yield record(
            "integrate",
            f"{name}/primitive",
            label,
            partial(check_primitive, expr, a, b, reference, area),
        )
        yield record(
            "integrate", f"{name}/definite", label, partial(check_definite, expr, a, b, area)
        )

    # Keep the signed affine argument intact: SymPy canonicalizes Abs(-x) to Abs(x).
    for slope in (1, -1, 2, -3):
        for position, root, lo, hi in (
            ("lower", 0, 0, 1),
            ("upper", 0, -1, 0),
            ("interior", 1, 0, 2),
            ("before", -1, 0, 1),
            ("after", 2, 0, 1),
        ):
            source = f"Abs({slope}*(x-({root})))"
            yield record(
                "integrate",
                f"absolute/{position}/{slope}",
                f"{source} on [{lo}, {hi}]",
                partial(check_absolute, source, slope, root, lo, hi),
            )
    yield record(
        "integrate", "guarded-frullani", "(a/a)*(exp(-x)-exp(-2*x))/x on [0, oo)", check_frullani
    )
    for name, text, reference in (
        ("cube-root", "x^(1/3)", X ** sp.Rational(1, 3)),
        ("mixed-roots", "x^(2/5) + 1/sqrt(x)", X ** sp.Rational(2, 5) + 1 / sp.sqrt(X)),
    ):
        for route, build in (
            ("from_sympy", partial(symrs_expr, reference.subs(X, sp.Symbol("x", positive=True)))),
            ("E", partial(sr.E, text)),
        ):
            yield record(
                "integrate", f"{name}/{route}", text, partial(check_fractional, build, reference)
            )
    yield record("integrate", "negative-assumption", "1/x, x < 0", check_negative_assumption)


def check_absolute(source: str, slope: int, root: int, lo: int, hi: int) -> None:
    result = candidate(lambda: sr.integrate(sr.E(source), ("x", lo, hi)))
    x = sp.Symbol("x", real=True)
    expected = sp.integrate(sp.Abs(slope * (x - root)), (x, lo, hi))
    compare(number(sr.to_sympy(result), from_candidate=True), number(expected), "absolute area")


def check_frullani() -> None:
    x, a = sr.symbols("x", "a")
    source = (a / a) * (sr.exp(-x) - sr.exp(-2 * x)) / x
    result = candidate(lambda: sr.integrate(source, (x, 0, sr.oo)))
    if "nonzero(a)" not in result.conditions:
        raise Wrong(f"lost nonzero(a) in {result.conditions}")
    body = sr.to_sympy(result.without_conditions())
    compare(number(body, from_candidate=True), mp.log(2), "Frullani integral")


def check_fractional(build: Callable[[], sr.Expr], reference: sp.Expr) -> None:
    source = candidate(build)
    result = candidate(lambda: sr.risch(source, "x", special=True))
    if result.antiderivative is None:
        raise Gap(f"no primitive: {result.unsupported_reason or result.status}")
    # On x > 0 the SymPy principal and SymRS real odd roots agree.
    chart = {sp.Symbol("x", positive=True): X}
    imported = sr.to_sympy(source).xreplace(chart)
    primitive = sr.to_sympy(result.antiderivative).xreplace(chart)
    oracle = numeric_function(reference)
    start = number(primitive.subs(X, 1), from_candidate=True)
    for point in (sp.Rational(1, 4), sp.Integer(2), sp.Integer(5)):
        t = number(point)
        original = number(imported.subs(X, point), from_candidate=True)
        compare(original, oracle(t), f"source at {point}")
        value = number(primitive.subs(X, point), from_candidate=True)
        compare(value - start, mp.quad(oracle, [1, t]), f"F({point}) - F(1)")


def check_negative_assumption() -> None:
    x = sr.Symbol("x", negative=True)
    assert isinstance(x, sr.Symbol)
    result = candidate(lambda: sr.risch(1 / x, x, special=True))
    primitive = result.antiderivative
    if primitive is None:
        raise Gap(f"no primitive: {result.unsupported_reason or result.status}")
    if primitive.without_conditions() == sr.E("log(x)").without_conditions():
        raise Wrong("log(x) is not a real primitive on x < 0")
    values = [
        candidate(partial(primitive.eval_f64, {x: float(p)}), primitive_point=Fraction(p))
        for p in (-1, -2)
    ]
    compare(mp.mpf(values[1] - values[0]), mp.log(2), "F(-2) - F(-1)", BINARY64_TOL)


def integral_cases(
    rng: random.Random,
) -> Iterable[tuple[str, sp.Expr, int | Fraction, int | Fraction]]:
    for i in range(3):
        a, b, c = (rng.randint(2, 6) for _ in range(3))
        u = a + b * X
        yield f"rational-{i}", (X + c) / (X**2 + a), -1, 1
        yield f"radical-{i}", X / sp.sqrt(a + b * X**2), 0, 2
        yield f"trig-{i}", sp.sin(b * X) * sp.cos(b * X) ** c, 0, Fraction(1, b)
        yield f"hyperbolic-{i}", sp.sinh(b * X) / sp.cosh(b * X) ** a, 0, Fraction(1, b)
        yield f"log-{i}", sp.log(u) ** 2 / u, 0, 1
        yield f"exp-{i}", (X + c) * sp.exp(-b * X), 0, 1
        yield f"inverse-trig-{i}", sp.atan(X / a), -1, 1
    # Preserve the Python division tree instead of canonicalizing 1/sqrt(Q) to Q**(-1/2).
    quadratic = sp.Pow(sp.sqrt(X**2 - 1), -1, evaluate=False)
    affine = sp.Pow(X * sp.sqrt(1 + X), -1, evaluate=False)
    yield "quadratic-exterior-positive", quadratic, 2, 3
    yield "quadratic-exterior-negative", quadratic, -3, -2
    yield "affine-radical-exterior", affine, 1, 2
    yield "affine-radical-interior", affine, Fraction(-3, 4), Fraction(-1, 4)
    yield "tangent", sp.tan(X), 0, Fraction(1, 2)
    yield "secant", sp.sec(X), 0, Fraction(1, 2)
    yield "cosech", 1 / sp.sinh(X), 1, 2
    yield "sech", 1 / sp.cosh(X), 0, 1
    yield "repeated-pole", 1 / ((X + 1) ** 2 * (X + 2)), 0, 1
    yield "chebyshev-binomial", X**3 * sp.sqrt(1 + X**2), 0, 1
    yield "gaussian", sp.exp(-(X**2)), 0, 1
    yield "exponential-circular", sp.exp(X) * sp.sin(2 * X), 0, 1
    yield "inverse-sine-by-parts", sp.asin(X), 0, Fraction(1, 2)


def check_primitive(
    expr: sp.Expr, a: Fraction, b: Fraction, f: NumericFunction, area: Number
) -> None:
    primitive = candidate(lambda: sr.integrate(symrs_expr(expr), str(X)))
    translated = sr.to_sympy(primitive)
    if translated.has(sp.Integral):
        raise Gap(f"unevaluated primitive: {translated}")
    evaluate = candidate_function(translated)
    points = sample_points(a, b)
    for point in (*points, a, b):
        t = fraction_value(point)
        value = evaluate(t)
        if not mp.isfinite(value) or not agree(mp.im(value), mp.mpf(0)):
            raise Wrong(
                f"returned primitive {translated} is not finite and real at x={point}: {mp.nstr(value, 18)}"
            )
        # The bridge does not carry all real-domain predicates; check them natively as well.
        native = candidate(
            partial(primitive.eval_f64, {str(X): float(point)}), primitive_point=point
        )
        compare(mp.mpf(native), value, f"primitive evaluation at x={point}", BINARY64_TOL)
    compare(evaluate(fraction_value(b)) - evaluate(fraction_value(a)), area, "F(b) - F(a)")
    derivative = candidate(lambda: sr.diff(primitive, str(X)))
    d = candidate_function(sr.to_sympy(derivative))
    for point in points:
        t = fraction_value(point)
        compare(mp.diff(evaluate, t), f(t), f"mpmath dF/dx at x={point}")
        compare(d(t), f(t), f"SymRS dF/dx at x={point}")


def check_definite(expr: sp.Expr, a: Fraction, b: Fraction, area: Number) -> None:
    converted = symrs_expr(expr)
    try:
        result = candidate(lambda: sr.integrate(converted, (str(X), a, b)))
    except RuntimeError as exc:
        # PyO3 exposes this explicit refusal to certify as RuntimeError, not NotImplementedError.
        if str(exc) != "exact integration certificate did not match the source":
            raise
        raise Gap(f"CertificateMismatch: {exc}") from exc
    compare(number(sr.to_sympy(result), from_candidate=True), area, "definite integral")


def simplify_suite(rng: random.Random) -> Iterable[Result]:
    trig = (
        "1 + tan(x)^2 - sec(x)^2 + cot(x)^2 - csc(x)^2",
        "sin(x)^2 + cos(x)^2 + cosh(x)^2 - sinh(x)^2",
        "3 + tan(x)^2 - sec(x)^2 + cot(x)^2",
        "2 + sin(x)^2 + cos(y)^2 - sinh(y)^2 + cosh(x)^2",
        "1 + tan(x)^2 - sec(x)^2 + cot(x)^2 - csc(y)^2",
        "sin(x)^2 + cos(x)^2 + sin(y)^2 + cos(y)^2",
    )
    logs = (
        "log(exp(t)*x^(-1)*y^(-1))",
        "log(a*x^(-1)*y^(-1)*z^(-1))",
        "log(x^(-1)*y^(-1))",
    )
    cases: list[tuple[str, str, int | None]] = [("trig", text, None) for text in trig]
    cases.extend(("log", text, None) for text in logs)
    for _ in range(12):
        k, scale = rng.randint(2, 7), rng.randint(1, 6)
        rational = f"(x^2-{k**2})/(x-{k})"
        text = f"({rng.choice(trig)}) + {scale}*{rng.choice(logs)} + {rational}"
        cases.append(("compound", text, k))
    for index, (family, text, canceled_root) in enumerate(cases):
        # Keep the unnormalized division tree in the parser, not in the reference.
        reference = sp.sympify(text.replace("^", "**"))
        yield record(
            "simplify",
            f"{family}-{index}",
            text,
            partial(check_simplification, text, sp.sympify(reference), canceled_root, rng),
        )


def check_simplification(
    text: str, reference: sp.Expr, canceled_root: int | None, rng: random.Random
) -> None:
    variables = sorted([s for s in reference.free_symbols if isinstance(s, sp.Symbol)], key=lambda symbol: symbol.name)
    oracle = numeric_function(reference, variables)
    # Positive dyadics below pi/2 avoid all poles, branch cuts, and canceled roots k >= 2.
    rows = [[rng.randint(8, 39) / 32 for _ in variables] for _ in range(5)]
    source = candidate(lambda: sr.E(text))
    result = candidate(lambda: sr.simplify(source))
    guards = set(result.conditions)
    if canceled_root is not None:
        guard = f"nonzero({sr.Symbol('x') - canceled_root})"
        if guard not in guards:
            raise Wrong(f"lost {guard} after cancellation: {guards}")
    # Expanded log products can strengthen nonzero(x) to real_positive(x).
    for name in ("x", "y", "z"):
        if f"{name}^(-1)" in text and guards.isdisjoint(
            {f"nonzero({name})", f"symrs::math::real_positive({name})"}
        ):
            raise Wrong(f"unguarded log denominator {name}: {guards}")
    for row in rows:
        bindings = dict(zip(map(str, variables), row))
        value = candidate(partial(result.eval_f64, bindings))
        compare(mp.mpf(value), oracle(*map(mp.mpf, row)), f"simplified at {bindings}", BINARY64_TOL)


def algebra_seams_suite(rng: random.Random) -> Iterable[Result]:
    x, t = sr.symbols("x", "risch::t0")
    for text, native in (
        ("2^(x/x)", sr.E(2) ** (x / x)),
        ("(x^2-1)/(x-1)", (x**2 - 1) / (x - 1)),
    ):
        yield record("algebra_seams", "parser", text, partial(check_parser, text, native))
    for name, source, elementary in (
        ("nested-exp", sr.exp(x) + sr.exp(t - sr.exp(x)), False),
        ("constant-log", sr.exp(x) + sr.log(1 + t), True),
    ):
        yield record(
            "algebra_seams", f"risch/{name}", source, partial(check_risch, source, x, elementary)
        )
    pairs = [(X**4 + 2 * X**2 + X + 1, X**3 + 1), (X**5 + 2, X**2)]
    for _ in range(8):
        degree = rng.randint(3, 5)
        right = rng.randint(2, 6) * X**degree + rng.randint(-5, 5) * X + rng.randint(1, 6)
        # Force a degree drop of at least two at the first pseudo-remainder.
        remainder = rng.randint(-3, 3) * X + rng.randint(1, 5)
        left = (rng.randint(2, 6) * X + rng.randint(-4, 4)) * right + remainder
        pairs.append((sp.expand(left), right))
    for i, (left, right) in enumerate(pairs):
        # Python exposes the Sylvester resultant, not the native PRS. Exercise it on
        # adjacent SymPy subresultants too; a defective last term need not equal Res.
        sequence = sp.subresultants(left, right, X)
        for j, (a, b) in enumerate(zip(sequence, sequence[1:])):
            expected = sp.resultant(a, b, X)
            yield record(
                "algebra_seams",
                f"resultant-{i}/prs-{j}",
                (a, b),
                partial(check_resultant, a, b, expected),
            )


def check_parser(text: str, native: sr.Expr) -> None:
    parsed = candidate(lambda: sr.E(text))
    if not native.conditions or set(parsed.conditions) != set(native.conditions):
        raise Wrong(f"parsed guards {parsed.conditions}, operator guards {native.conditions}")
    if not parsed.without_conditions().equals(native.without_conditions()):
        raise Wrong(f"parsed {parsed}, operator value {native}")


def check_risch(source: sr.Expr, variable: sr.Symbol, elementary: bool) -> None:
    result = candidate(lambda: sr.risch(source, variable))
    if result.status == "unsupported":
        raise Gap(f"unsupported: {result.unsupported_reason}")
    if (result.status == "elementary") != elementary:
        raise Wrong(f"incorrect Risch classification: {result.status}")
    if elementary and (
        result.antiderivative is None or not sr.diff(result.antiderivative, variable).equals(source)
    ):
        raise Wrong(f"invalid primitive: {result.antiderivative}")


def check_resultant(left: sp.Expr, right: sp.Expr, expected: sp.Expr) -> None:
    value = candidate(lambda: resultant(symrs_expr(left), symrs_expr(right), "x"))
    actual = sr.to_sympy(value)
    if actual != expected:
        raise Wrong(f"got {actual}, expected {expected}")


def differentiation_suite(rng: random.Random) -> Iterable[Result]:
    expressions = [
        sp.sin(sp.exp(X)) * sp.cos(sp.log(1 + X**2)),
        sp.atan(X) + sp.asinh(2 * X),
        sp.sqrt(2 + X**2) / (1 + X**2),
        sp.tanh(X) * sp.exp(-(X**2)),
        sp.erf(X) + sp.sin(X) ** 3,
        *(
            sp.log(a + X**2) * sp.cos(b * X) / (1 + X**2)
            for a, b in ((rng.randint(2, 7), rng.randint(2, 7)) for _ in range(4))
        ),
    ]
    for i, expr in enumerate(expressions):
        for order in (1, 2):
            yield record(
                "diff", f"case-{i}/order-{order}", expr, partial(check_derivative, expr, order)
            )


def check_derivative(expr: sp.Expr, order: int) -> None:
    derivative = candidate(lambda: sr.diff(symrs_expr(expr), str(X), order))
    expected = sp.diff(expr, X, order)
    translated = sr.to_sympy(derivative)
    residual = sp.simplify(translated - expected)
    if residual.is_zero is False and not residual.free_symbols:
        raise Wrong(f"nonzero symbolic derivative residual: {residual}")
    actual, oracle, f = (
        candidate_function(translated),
        numeric_function(expected),
        numeric_function(expr),
    )
    for point in sample_points(Fraction(-1), Fraction(2)):
        t = fraction_value(point)
        numerical_derivative = mp.diff(f, t, order)
        check_oracles(oracle(t), numerical_derivative, f"d^{order}({expr}) at x={point}")
        compare(actual(t), numerical_derivative, f"derivative at x={point}")


def limit_suite(rng: random.Random) -> Iterable[Result]:
    k = rng.randint(2, 7)
    cases: list[tuple[str, sp.Expr, sp.Expr, Direction]] = [
        ("removable-trig", sp.sin(k * X) / X, sp.S.Zero, "both"),
        ("removable-exp", (sp.exp(X) - 1) / X, sp.S.Zero, "both"),
        ("shifted-rational", (X**2 - k**2) / (X - k), sp.Integer(k), "both"),
        ("log-right", X * sp.log(X), sp.S.Zero, "+"),
        ("absolute-right", sp.Abs(X) / X, sp.S.Zero, "+"),
        ("absolute-left", sp.Abs(X) / X, sp.S.Zero, "-"),
        ("positive-pole", 1 / X, sp.S.Zero, "+"),
        ("negative-pole", 1 / X, sp.S.Zero, "-"),
        ("positive-infinity", sp.atan(X), sp.oo, "both"),
        ("negative-infinity", X / sp.sqrt(1 + X**2), -sp.oo, "both"),
        ("infinite-growth", X**2, sp.oo, "both"),
    ]
    for name, expr, target, side in cases:
        yield record(
            "limit",
            name,
            f"{expr}, x -> {target} ({side})",
            partial(check_limit, expr, target, side),
        )


def check_limit(expr: sp.Expr, target: sp.Expr, side: Direction) -> None:
    expected = number(sp.limit(expr, X, target, dir="+-" if side == "both" else side))
    f = numeric_function(expr)
    if target == sp.oo:
        approaches: Sequence[NumericFunction] = (lambda t: f(1 / t),)
        bound = sr.oo
    elif target == -sp.oo:
        approaches = (lambda t: f(-1 / t),)
        bound = -sr.oo
    else:
        center = number(target)

        def approach_from(sign: int, step: Number) -> Number:
            return f(center + sign * step)

        approaches = tuple(
            partial(approach_from, sign)
            for sign in ((-1, 1) if side == "both" else (1 if side == "+" else -1,))
        )
        bound = symrs_expr(target)
    for approach in approaches:
        if mp.isinf(expected):
            # A sequence of finite, same-sign, growing values checks the signed-infinity oracle.
            values = [approach(mp.mpf(10) ** -k) for k in (3, 6, 9, 12)]
            assert all(mp.isfinite(v) and mp.sign(v) == mp.sign(expected) for v in values)
            assert all(abs(q) > 10 * abs(p) for p, q in zip(values, values[1:]))
        else:
            # Shrinking positive steps also handle slow extrapolation, e.g. x*log(x).
            with mp.workdps(2 * DIGITS):
                for k in (16, 24, 40):
                    check_oracles(approach(mp.mpf(10) ** -k), expected, str(expr), f"2e-{k - 3}")
    value = candidate(lambda: sr.limit(symrs_expr(expr), str(X), bound, direction=side))
    if isinstance(value, sr.LimitResult):
        if value.is_positive_infinity:
            actual = mp.inf
        elif value.is_negative_infinity:
            actual = -mp.inf
        else:
            expr_val = value.expr
            if expr_val is None:
                raise AssertionError(f"limit returned no finite expression: {value!r}")
            actual = number(sr.to_sympy(expr_val), from_candidate=True)
    elif isinstance(value, sr.Expr):
        actual = number(sr.to_sympy(value), from_candidate=True)
    else:
        actual = mp.mpf(value)
    compare(actual, expected, "limit")


def series_suite(rng: random.Random) -> Iterable[Result]:
    center = rng.randint(2, 4)
    for name, expr, point, order in (
        ("exponential-circular", sp.exp(X) * sp.sin(X), 0, 8),
        ("shifted-log", sp.log(1 + X), center, 5),
        ("shifted-root", sp.sqrt(X), center, 5),
        ("geometric", 1 / (1 - X), 0, 7),
        ("laurent-sine", 1 / sp.sin(X), 0, 6),
        ("shifted-laurent", sp.exp(X - center) / (X - center) ** 3, center, 4),
    ):
        yield record(
            "series",
            name,
            f"{expr}, center={point}, degree={order}",
            partial(check_series, expr, point, order),
        )


def check_series(expr: sp.Expr, point: int, order: int) -> None:
    expected = sp.series(expr, X, point, order + 1).removeO()
    expansion = candidate(lambda: sr.series(symrs_expr(expr), str(X), point, order))
    # The bridge materializes nonzero guards as Piecewise; compare the formal Laurent body.
    actual = sr.to_sympy(expansion.without_conditions())
    delta = sp.Dummy("delta")
    expected = sp.expand(expected.subs(X, point + delta))
    actual = sp.expand(actual.subs(X, point + delta))
    powers = set()
    for term in (*sp.Add.make_args(actual), *sp.Add.make_args(expected)):
        coefficient, power = term.as_coeff_exponent(delta)
        if coefficient.has(delta) or not power.is_Integer:
            raise Wrong(f"expected a Taylor/Laurent polynomial in x - {point}, got {actual}")
        powers.add(power)
    for power in sorted(powers):
        got, want = actual.coeff(delta, power), expected.coeff(delta, power)
        if sp.simplify(got - want) != 0:
            compare(
                number(got, from_candidate=True),
                number(want),
                f"coefficient of (x - {point})^{power}",
            )


def solve_suite(rng: random.Random) -> Iterable[Result]:
    r, s = rng.sample(range(1, 8), 2)
    univariate = [
        ("repeated-and-distinct", (X - r) ** 2 * (X + s) * (X - r - 1)),
        ("radical-roots", X**2 - 2),
        ("one-real-cubic", X**3 + X - 1),
        ("no-real-roots", X**2 + 1),
        ("rational-pole", (X - r) * (X + s) / (X - r - 1)),
    ]
    for name, expr in univariate:
        yield record("solve", f"solve/{name}", expr, partial(check_solve, expr))
    for name, expr in [
        *univariate,
        ("exponential", sp.exp(X) - 2),
        ("nested-log", sp.log(1 + X) - 1),
    ]:
        yield record("solve", f"solveset/{name}", expr, partial(check_solveset, expr))
    for name, equations in (
        ("circle-line", (X**2 + Y**2 - 2, X - Y)),
        ("four-real-points", (X**2 - 2, Y**2 - 3)),
        ("shifted-parabola", (Y - X**2, Y - (r - s) * X - r * s)),
        ("empty-real-system", (X**2 + Y**2 + 1, X - Y)),
    ):
        yield record(
            "solve", f"solve_real_system/{name}", equations, partial(check_system, equations)
        )


def check_solve(expr: sp.Expr) -> None:
    expected = finite_reference_roots(expr)
    result = candidate(lambda: sr.solve(symrs_expr(expr), str(X), domain=sr.Reals))
    rows = [(root_value(next(iter(row.values()))),) for row in result if len(row) == 1]
    if len(rows) != len(result):
        raise Wrong(f"expected one coordinate per root, got {result}")
    check_roots((expr,), (X,), rows, expected)


def check_solveset(expr: sp.Expr) -> None:
    expected = finite_reference_roots(expr)
    solution = candidate(lambda: sr.solveset(symrs_expr(expr), str(X))).as_dict()
    if solution["kind"] == "empty":
        check_roots((expr,), (X,), [], expected)
    elif solution["kind"] == "finite":
        rows = [(root_value(root),) for root in solution["elements"]]
        check_roots((expr,), (X,), rows, expected)
    else:
        raise Gap(f"non-enumerable {solution['kind']} result on a finite-reference case")


def finite_reference_roots(expr: sp.Expr) -> list[tuple[sp.Expr, ...]]:
    roots = sp.solveset(expr, X, domain=sp.S.Reals)
    if roots is sp.S.EmptySet:
        return []
    if not isinstance(roots, sp.FiniteSet):
        raise AssertionError(f"expected a finite SymPy reference for {expr}, got {roots}")
    return [(root,) for root in roots]


def check_system(equations: tuple[sp.Expr, ...]) -> None:
    expected = [
        row for row in sp.solve_poly_system(equations, X, Y) if all(value.is_real for value in row)
    ]
    result = candidate(
        lambda: sr.solve_real_system([symrs_expr(eq) for eq in equations], [str(X), str(Y)])
    )
    rows = [tuple(root_value(root) for root in row) for row in result]
    check_roots(equations, (X, Y), rows, expected)


def root_value(root: sr.Expr | sr.RealRoot) -> sp.Expr:
    if isinstance(root, sr.RealRoot):
        value = root.approx(DIGITS).as_rational()
        return sp.Float(sp.Rational(value.numerator, value.denominator), DIGITS)
    return sr.to_sympy(root)


def check_roots(
    equations: tuple[sp.Expr, ...],
    variables: tuple[sp.Symbol, ...],
    actual: Sequence[tuple[sp.Expr, ...]],
    expected: Sequence[tuple[sp.Expr, ...]],
) -> None:
    functions = [numeric_function(equation, variables) for equation in equations]
    root_tol = "2e-30"
    returned_points = []
    for row in actual:
        if len(row) != len(variables):
            raise Wrong(f"root tuple {row} has wrong dimension")
        points = tuple(number(value, from_candidate=True) for value in row)
        if not all(mp.isfinite(t) and agree(mp.im(t), mp.mpf(0), root_tol) for t in points):
            raise Wrong(f"non-real or non-finite returned root {row}")
        for equation, f in zip(equations, functions):
            compare(f(*points), mp.mpf(0), f"residual of {equation} at {row}", root_tol)
        if not any(isinstance(value, sp.Float) for value in row):
            bindings = dict(zip(variables, row))
            for equation in equations:
                if sp.checksol(equation, bindings) is False:
                    raise Wrong(f"SymPy rejected returned root {row} in {equation}")
        returned_points.append(points)
    for row in expected:
        reference = tuple(map(number, row))
        if not any(
            all(agree(a, b, root_tol) for a, b in zip(points, reference))
            for points in returned_points
        ):
            raise Wrong(f"missing real root {row}; returned {actual}")
    for row, points in zip(actual, returned_points):
        if not any(
            all(agree(a, number(b), root_tol) for a, b in zip(points, ref)) for ref in expected
        ):
            raise Wrong(f"unexpected real root {row}; reference roots {expected}")


def special_suite(rng: random.Random) -> Iterable[Result]:
    x = sr.Symbol(str(X))
    functions: list[
        tuple[str, Callable[[], sr.Expr], NumericFunction, Fraction, Fraction, int | None]
    ] = [
        ("erf", lambda: sr.erf(x), mp.erf, Fraction(-3), Fraction(3), None),
        ("erfc", lambda: sr.erfc(x), mp.erfc, Fraction(-2), Fraction(3), None),
        ("gamma", lambda: sr.gamma(x), mp.gamma, Fraction(1, 4), Fraction(6), None),
        ("gamma", lambda: sr.gamma(x), mp.gamma, Fraction(-7, 4), Fraction(-5, 4), None),
        ("digamma", lambda: sr.digamma(x), mp.digamma, Fraction(1, 4), Fraction(6), None),
        (
            "besselj",
            lambda: sr.besselj(2, x),
            lambda t: mp.besselj(2, t),
            Fraction(-4),
            Fraction(4),
            2,
        ),
        (
            "bessely",
            lambda: sr.bessely(1, x),
            lambda t: mp.bessely(1, t),
            Fraction(1, 4),
            Fraction(6),
            1,
        ),
        (
            "polylog",
            lambda: sr.polylog(2, x),
            lambda t: mp.polylog(2, t),
            Fraction(-1),
            Fraction(1),
            2,
        ),
        ("product_log", lambda: sr.product_log(x), mp.lambertw, Fraction(-1, 3), Fraction(4), None),
        ("fresnel_s", lambda: sr.fresnel_s(x), mp.fresnels, Fraction(-2), Fraction(2), None),
    ]
    for i, (name, symbolic, oracle, a, b, order) in enumerate(functions):
        points = (*sample_points(a, b), a + (b - a) * Fraction(rng.randint(1, 31), 32))
        description = f"{name} on [{a}, {b}]" + (f", order={order}" if order is not None else "")
        yield record(
            "special",
            f"eval_f64/{name}-{i}",
            description,
            partial(check_special_expr, symbolic, oracle, points),
        )
        evaluate = partial(sr.eval_special, name, order=order)
        yield record(
            "special",
            f"eval_special/{name}-{i}",
            description,
            partial(check_special, evaluate, oracle, points),
        )


def check_special_expr(
    symbolic: Callable[[], sr.Expr], oracle: NumericFunction, points: Sequence[Fraction]
) -> None:
    expression = candidate(symbolic)
    check_special(lambda value: expression.eval_f64({str(X): value}), oracle, points)


def check_special(
    evaluate: Callable[[float], float], oracle: NumericFunction, points: Sequence[Fraction]
) -> None:
    for point in points:
        p = float(point)
        value = candidate(partial(evaluate, p))
        compare(mp.mpf(value), oracle(mp.mpf(p)), f"special value at x={point}", BINARY64_TOL)


if __name__ == "__main__":
    raise SystemExit(main())
