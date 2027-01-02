"""Cross-check nonlinear real arithmetic with the z3 executable (no z3py required).

Run `just verify-z3` with SymRS installed and z3 on PATH. Replay the actual
SymRS models, not the reference points in crates/cs/verify/tests/smtlib_qfnra_corpus.rs.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator
from fractions import Fraction

from symrs import Eq, Expr, Formula, Ne, Q, Symbol, exists, forall, symbols
from symrs.interop import export_smtlib2, parse_smtlib2
from symrs.verify import SmtFormula, SmtModel, smt_solve


def qf_cases() -> Iterator[tuple[str, str, Formula | SmtFormula]]:
    """The offline Rust corpus, using its names and reference verdicts."""
    x, y = symbols("x y")
    radius = x**2 + y**2
    ellipsoid = x**2 + 4 * y**2 <= 9
    yield "rational_circle_slice", "sat", (Eq(radius, 1) & Eq(x, Q(3, 5)) & (y > 0))
    yield "ellipsoid_closed_tangent", "sat", (ellipsoid & (x >= 3))
    yield "ellipsoid_strict_tangent_gap", "unsat", (ellipsoid & (x > 3))
    yield "annulus_outside_clearance", "unsat", ((radius >= 4) & (radius < 3))
    yield (
        "intersecting_equal_circles",
        "sat",
        (Eq(radius, 1) & Eq((x - 1) ** 2 + y**2, 1) & (y > 0)),
    )
    yield "parabolic_support_line", "sat", ((y >= x**2) & (y <= 2 * x - 1))
    yield "parabolic_support_line_strict", "unsat", ((y > x**2) & (y <= 2 * x - 1))
    yield "cubic_cusp_tip_removed", "unsat", (Eq(y**2, x**3) & (x <= 0) & Ne(y, 0))
    yield "hyperbola_inside_a_box", "unsat", (Eq(x * y, 1) & (x**2 < 1) & (y**2 <= 1))

    v, t, a, b, i, u, p, covariance = symbols("v t a b i u p covariance")
    covariance_bound = Eq(a + b, 2) & (a >= 0) & (b >= 0) & (a * b >= covariance**2)
    yield "braking_at_distance_limit", "sat", ((v**2 <= 36) & (v >= 6))
    yield "braking_past_distance_limit", "unsat", ((v**2 <= 36) & (v > 6))
    yield "projectile_landing_time", "sat", (Eq(1 + 4 * t - 5 * t**2, 0) & (t >= 0))
    yield "routh_cubic_stable", "sat", ((a * b > 2) & (a > 0) & (b > 0))
    yield (
        "routh_cubic_outside_stable_region",
        "unsat",
        ((a * b > 1) & (a > 0) & (a <= 1) & (b > 0) & (b <= 1)),
    )
    yield "resistive_load_power_limit", "unsat", (Eq(v, 2 * i) & (v * i <= 8) & (i > 2))
    yield (
        "bistable_mass_action_interior_equilibrium",
        "sat",
        (Eq(u * (1 - u) * (u - Q(1, 4)), 0) & (u > 0) & (u < 1)),
    )
    yield (
        "isothermal_gas_feasible_pressure_and_volume",
        "sat",
        (Eq(p * v, Q(3, 2)) & (p > 1) & (p < 2) & (v >= 1)),
    )
    yield "covariance_matrix_at_rank_boundary", "sat", (covariance_bound & (covariance >= 1))
    yield "covariance_exceeds_trace_bound", "unsat", (covariance_bound & (covariance > 1))
    yield "strict_quadratic_lyapunov_descent", "unsat", (((Q(3, 4) * x) ** 2 >= x**2) & Ne(x, 0))

    root_two = Eq(x**2, 2)
    yield (
        "positive_root_narrow_rational_sandwich",
        "sat",
        (root_two & (x > Q(140, 99)) & (x < Q(99, 70))),
    )
    yield "positive_root_above_upper_convergent", "unsat", (root_two & (x >= Q(99, 70)))
    yield "negative_cubic_root_on_selected_branch", "sat", (Eq(x**3, -2) & (x > -2) & (x < -1))
    yield (
        "quartic_only_outer_positive_root",
        "sat",
        (Eq((x**2 - 2) * (x**2 - 3), 0) & (x**2 > 2) & (x > 0)),
    )
    yield "nested_radical_fiber", "sat", (root_two & Eq(y**2, x) & (y > 0))
    yield "order_independent_quadratic_roots", "sat", (root_two & Eq(y**2, 3) & (x > 0) & (y > x))
    yield "positive_quartic_has_no_real_zero", "unsat", (Eq(x**4 + x**2 + 1, 0))
    yield (
        "rational_point_in_open_cubic_cell",
        "sat",
        ((x**3 < Q(1, 4)) & (x > Q(1, 2)) & (x < Q(2, 3))),
    )
    yield (
        "all_repeated_roots_excluded",
        "unsat",
        (Eq((x + 2) ** 2 * (x - 1) ** 4, 0) & Ne(x, -2) & Ne(x, 1)),
    )

    enabled = SmtFormula.proposition("enabled")
    tripped = SmtFormula.proposition("tripped")
    yield (
        "actuator_saturation_mode",
        "sat",
        (enabled.iff(x**2 >= 4) & enabled.implies(x <= -2) & enabled),
    )
    yield "learn_conflict_and_take_other_branch", "sat", ((x**2 < 0) | (Eq(y**2, 2) & (y > 0)))
    yield (
        "both_algebraic_alternatives_conflict",
        "unsat",
        ((root_two & (x > 0) & (x < 1)) | (Eq(x**2, 3) & (x >= 2))),
    )
    yield (
        "boolean_mode_contradicts_energy_cap",
        "unsat",
        (enabled.iff(y**2 >= 1) & enabled & (y**2 <= Q(1, 2))),
    )
    yield (
        "negated_strict_atom_keeps_irrational_boundary",
        "sat",
        ((x**2 >= 2) & ~(x**2 > 2) & (x > 0)),
    )
    yield "trip_is_strict_at_threshold", "sat", (tripped.iff(x**3 > 1) & ~tripped & Eq(x, 1))
    yield "negated_equivalence_on_nonnegative_branch", "unsat", ((x >= 0) & ~(x**2 < 1).iff(x < 1))
    yield "not_disequal_and_not_below_cubic_root", "sat", (~Ne(x**3, 8) & ~(x < 2))

    motzkin = 1 + x**4 * y**2 + x**2 * y**4 - 3 * x**2 * y**2
    robinson = (
        x**6 + y**6 + 1 + 3 * x**2 * y**2 - x**4 * y**2 - x**2 * y**4 - x**4 - y**4 - x**2 - y**2
    )
    zero_section = (x >= 0) & (x <= 0)
    yield "motzkin_has_no_negative_point", "unsat", (motzkin < 0)
    yield "motzkin_has_a_zero_on_the_positive_section", "sat", ((motzkin <= 0) & Eq(x, 1) & (y > 0))
    yield "robinson_has_no_negative_point_in_affine_chart", "unsat", (robinson < 0)
    yield (
        "nullified_polynomial_allows_algebraic_fiber",
        "sat",
        (zero_section & (x * (y**2 + 1) >= 0) & Eq(y**2, 2) & (y > 0)),
    )
    yield (
        "nullified_polynomial_cannot_be_strictly_positive",
        "unsat",
        (zero_section & (x**2 * y**2 + x * y > 0)),
    )
    yield (
        "quadratic_loses_leading_coefficient_on_section",
        "sat",
        (Eq(x, 0) & Eq(x * y**2 + y, 3) & (y > 0)),
    )
    yield (
        "repeated_specialized_root_is_excluded",
        "unsat",
        (zero_section & ((y**2 - x) ** 2 <= 0) & Ne(y, 0)),
    )
    yield (
        "shared_factor_excluded_from_both_equations",
        "unsat",
        (Eq((x + y) * (y - 1), 0) & Eq((x + y) * (y + 1), 0) & Ne(x + y, 0)),
    )
    yield "normal_crossing_with_origin_removed", "sat", (Eq(x * y, 0) & (radius > 0) & (x > 0))
    yield "no_negative_quartic_sum_of_squares", "unsat", ((y - x**2) ** 2 + (x - y) ** 2 < 0)


def nra_cases() -> Iterator[tuple[str, str, tuple[tuple[str, Expr], ...], Formula]]:
    x, y = symbols("x y")
    yield "nonnegative_square", "sat", (("forall", x),), x**2 >= 0
    yield "positive_square_root", "sat", (("exists", x),), Eq(x**2, 2) & (x > 0)
    yield "negative_square", "unsat", (("exists", x),), Eq(x**2, -1)
    every_input = (("forall", x), ("exists", y))
    yield "cube_is_onto", "sat", every_input, Eq(y**3, x)
    yield "square_is_not_onto", "unsat", every_input, Eq(y**2, x)
    yield "square_lower_bound", "sat", (("exists", x), ("forall", y)), y**2 >= x


def pin(variable: Expr, polynomial: Expr, interval: tuple[Fraction, Fraction]) -> Formula:
    """The defining polynomial alone could select a different real root."""
    (indeterminate,) = polynomial.free_symbols()
    lo, hi = interval
    return Eq(polynomial.subs(indeterminate, variable), 0) & (variable > lo) & (variable < hi)


def model_constraints(model: SmtModel, query: str) -> Iterator[Formula | SmtFormula]:
    for name, sort in parse_smtlib2(query).declarations.items():
        if sort == "Bool":
            truth = model.proposition(name)
            if truth is None:
                raise ValueError(f"Missing Boolean assignment: {name}")
            prop = SmtFormula.proposition(name)
            yield prop if truth else ~prop
        else:
            variable = Symbol(name)
            value = model.real(variable)
            if value is None:
                raise ValueError(f"Missing real assignment: {name}")
            value.verify_certificate()
            yield pin(variable, value.polynomial, value.isolating_interval)


def nra_query(prefix: tuple[tuple[str, Expr], ...], body: Formula) -> str:
    # SymRS exports the quantifier-free matrix; bind its variables instead of declaring them.
    script = export_smtlib2([body])
    (assertion,) = (line for line in script.splitlines() if line.startswith("(assert "))
    term = assertion.removeprefix("(assert ").removesuffix(")")
    for kind, var in reversed(prefix):
        term = f"({kind} (({var} Real)) {term})"
    return f"(set-logic NRA)\n(assert {term})\n(check-sat)\n"


def check(z3: str, name: str, query: str, expected: str, actual: str) -> None:
    proc = subprocess.run(
        [z3, "-in", "-smt2"], input=query, text=True, capture_output=True, timeout=15
    )
    verdict = proc.stdout.strip()
    if proc.returncode or not expected == actual == verdict:
        raise SystemExit(
            f"{name}: expected {expected}, SymRS {actual}, Z3 {verdict!r}\n{proc.stderr}{query}"
        )


def main() -> None:
    z3 = shutil.which("z3")
    if not z3:
        raise SystemExit("z3 is required on PATH (no Python bindings needed)")
    models = qf_count = 0
    for name, expected, formula in qf_cases():
        result = smt_solve(formula)
        query = export_smtlib2([formula])
        check(z3, name, query, expected, result.status)
        if result.is_sat:
            model = result.model
            if model is None or not model.satisfies(formula):
                raise SystemExit(f"{name}: invalid SymRS model")
            replay = export_smtlib2([formula, *model_constraints(model, query)])
            check(z3, f"{name} model", replay, "sat", result.status)
            models += 1
        qf_count += 1
    print(f"QF_NRA: {qf_count} verdicts agree; {models} exact SAT models verified")

    nra_count = witnesses = 0
    for name, expected, prefix, body in nra_cases():
        sentence = body
        for kind, var in reversed(prefix):
            sentence = {"exists": exists, "forall": forall}[kind](var, sentence)
        decision = sentence.decide()
        status = "sat" if decision.is_true else "unsat" if decision.is_false else "unknown"
        check(z3, name, nra_query(prefix, body), expected, status)
        # Only an outer existential denotes a fixed witness; inner choices may depend on universals.
        outer, variable = prefix[0]
        if decision.is_true and outer == "exists":
            if decision.witness is None:
                raise SystemExit(f"{name}: missing existential witness")
            value = decision.witness[str(variable)]
            fixed = pin(variable, value.defining_polynomial, value.isolating_interval)
            check(z3, f"{name} witness", nra_query(prefix, body & fixed), "sat", status)
            witnesses += 1
        nra_count += 1
    print(f"NRA: {nra_count} verdicts agree; {witnesses} outer existential witnesses verified")


if __name__ == "__main__":
    main()
