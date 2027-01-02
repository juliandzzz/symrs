"""Closed-loop contracts between symbolic producers and their downstream consumers."""

from fractions import Fraction
from math import cos, sin, sqrt

import numpy as np
import pytest
import symrs as sr
from symrs.ml import matrix_calc as mc
from symrs.qft import lattice
from symrs.real_geometry import RealFormula


def test_calculus_round_trip_through_symbolic_and_numeric_consumers() -> None:
    mp = pytest.importorskip("mpmath")
    x = sr.Symbol("x", real=True)
    integrand = (1 + x**2) ** sr.Q(-3, 2)

    primitive = sr.integrate(integrand, x)
    derivative = sr.diff(primitive, x)
    assert sr.simplify(derivative - integrand).is_zero()

    integral = sr.integrate(derivative, (x, 0, 2))
    assert sr.simplify(integral - (primitive.subs(x, 2) - primitive.subs(x, 0))).is_zero()

    evaluate = sr.lambdify(x, primitive)
    evaluate_derivative = sr.lambdify(x, derivative, modules="mpmath")
    with mp.workdps(40):
        expected = 2 / mp.sqrt(5)
        assert mp.almosteq(mp.quad(evaluate_derivative, [0, 2]), expected)
        assert integral.eval_f64({}) == pytest.approx(float(expected), rel=1e-12)
        assert evaluate(2.0) - evaluate(0.0) == pytest.approx(float(expected), rel=1e-12)
        assert primitive.eval_f64({x: 2.0}) - primitive.eval_f64({x: 0.0}) == pytest.approx(
            float(expected), rel=1e-12
        )


def test_improper_algebraic_tail_differentiates_with_respect_to_its_lower_bound() -> None:
    mp = pytest.importorskip("mpmath")
    t, x = sr.symbols("t x", positive=True)
    profile = 3 / t * (1 + t**2) ** sr.Q(-5, 2)

    tail = sr.integrate(profile, (t, x, sr.oo))
    slope = sr.diff(tail, x)
    assert sr.simplify(slope + profile.subs(t, x), full=True).is_zero()

    evaluate_profile = sr.lambdify(t, profile, modules="mpmath")
    evaluate_tail = sr.lambdify(x, tail, modules="mpmath")
    with mp.workdps(40):
        for cutoff in (1, 2):
            expected = mp.quad(evaluate_profile, [cutoff, mp.inf])
            assert mp.almosteq(evaluate_tail(cutoff), expected)
            assert tail.eval_f64({x: float(cutoff)}) == pytest.approx(float(expected), rel=1e-12)
            assert slope.eval_f64({x: float(cutoff)}) == pytest.approx(
                -float(evaluate_profile(cutoff)), rel=1e-12
            )


def test_tangent_antiderivative_evaluates_without_rewriting_log_abs() -> None:
    mp = pytest.importorskip("mpmath")
    x = sr.Symbol("x")
    integrand = sr.tan(x)
    primitive = sr.integrate(integrand, x)
    derivative = sr.diff(primitive, x)
    evaluate = sr.lambdify(x, primitive)
    with mp.workdps(40):
        area = float(mp.quad(mp.tan, [0, 0.5]))
        assert evaluate(0.5) - evaluate(0.0) == pytest.approx(area, rel=1e-12)
        assert primitive.eval_f64({x: 0.5}) - primitive.eval_f64({x: 0.0}) == pytest.approx(
            area, rel=1e-12
        )
        assert derivative.eval_f64({x: 0.5}) == pytest.approx(float(mp.tan(0.5)), rel=1e-12)


def test_special_derivatives_retain_guards_through_both_numeric_paths() -> None:
    mp = pytest.importorskip("mpmath")
    x = sr.Symbol("x")
    cases = (
        (sr.erf(x), mp.erf, 0.5),
        (sr.log_integral(x), mp.li, 2.0),
        (sr.product_log(x), mp.lambertw, 0.5),
        (sr.polylog(2, x), lambda z: mp.polylog(2, z), 0.5),
    )
    with mp.workdps(40):
        for source, reference, point in cases:
            derivative = sr.diff(source, x)
            assert derivative.conditions
            expected = float(mp.diff(reference, point))
            assert derivative.eval_f64({x: point}) == pytest.approx(expected, rel=1e-12)
            assert sr.lambdify(x, derivative)(point) == pytest.approx(expected, rel=1e-12)


def test_algebraic_solutions_substitute_back_into_equation() -> None:
    x = sr.Symbol("x")
    polynomial = x**2 - 2
    solutions = sr.solve(sr.Eq(polynomial, 0), x, domain=sr.Reals)

    assert len(solutions) == 2
    for solution in solutions:
        sol_x = solution[x]
        assert isinstance(sol_x, sr.Expr)
        residual = polynomial.subs({x: sol_x})
        assert sr.simplify(residual).is_zero()
        assert residual.eval_f64({}) == pytest.approx(0.0, abs=1e-12)
    assert sorted(
        val.eval_f64({}) for solution in solutions if isinstance((val := solution[x]), sr.Expr)
    ) == pytest.approx([-sqrt(2), sqrt(2)], rel=1e-12)


def test_transcendental_solution_substitutes_into_its_original_logarithm() -> None:
    x = sr.Symbol("x")
    equation = sr.log(x + 1) - 2
    [solution] = sr.solve(sr.Eq(equation, 0), x, domain=sr.Reals)

    sol_x = solution[x]
    assert isinstance(sol_x, sr.Expr)
    residual = equation.subs({x: sol_x})
    assert sr.simplify(residual).is_zero()
    assert residual.eval_f64({}) == pytest.approx(0.0, abs=1e-12)


def test_recurrence_closed_form_satisfies_forcing_and_initial_conditions() -> None:
    n = sr.Symbol("n")
    coefficients = [-2, 1]
    solution = sr.rsolve(coefficients, n, n, initial_conditions={0: 3})

    expected = 2  # Extend a(0) = 3 backward by one step.
    for index in range(-1, 7):
        value = sr.simplify(solution.expr.subs(n, index))
        assert value.as_rational() == expected
        assert solution.value_at(index) == value
        residual = sum(c * solution.expr.subs(n, index + j) for j, c in enumerate(coefficients))
        assert sr.simplify(residual - n.subs(n, index)).is_zero()
        assert solution.expr.eval_f64({n: float(index)}) == pytest.approx(expected, rel=1e-12)
        expected = 2 * expected + index


def test_recurrence_closed_form_evaluates_negative_characteristic_root() -> None:
    n = sr.Symbol("n")
    solution = sr.rsolve([2, 1], 0, n, initial_conditions={0: 3})

    for index in (-2, -1, 0, 1, 2, 3):
        expected = 3 * Fraction(-2) ** index
        substituted = sr.simplify(solution.expr.subs(n, index))
        assert substituted == solution.value_at(index) == expected
        assert solution.expr.eval_f64({n: float(index)}) == pytest.approx(
            float(expected), rel=1e-12
        )


def test_first_order_ode_solution_satisfies_equation_and_initial_value() -> None:
    x, y = sr.symbols("x", "y")
    function = y(x)
    solution = sr.dsolve(sr.Eq(x * sr.diff(function, x) + 2 * function, 0), function, ics={y(2): 3})

    value = solution.expr
    assert value.subs(x, 2).as_rational() == 3
    assert sr.simplify(x * sr.diff(value, x) + 2 * value).is_zero()
    assert sr.lambdify(x, value)(3.0) == pytest.approx(4 / 3, rel=1e-12)


def test_second_order_ode_solution_satisfies_equation_and_initial_jet() -> None:
    x, y = sr.symbols("x", "y")
    function = y(x)
    equation = sr.Eq(sr.diff(function, x, 2) + function, 0)
    initial_jet = {y(0): 1, sr.diff(function, x).subs(x, 0): 2}
    solution = sr.dsolve(equation, function, ics=initial_jet)

    value = solution.expr
    assert sr.simplify(value.subs(x, 0)).as_rational() == 1
    assert sr.simplify(sr.diff(value, x).subs(x, 0)).as_rational() == 2
    assert sr.simplify(sr.diff(value, x, 2) + value).is_zero()
    assert value.eval_f64({x: 0.75}) == pytest.approx(cos(0.75) + 2 * sin(0.75), rel=1e-12)


def test_matrix_witness_satisfies_rank_and_norm_in_exact_and_numeric_algebra() -> None:
    x = sr.Symbol("x")
    template = sr.Matrix([[4, x], [x, 1]])
    constraints = [
        mc.MatrixWitnessConstraint.rank(template, 1),
        mc.MatrixWitnessConstraint.op_norm(template, "==", 5),
    ]
    witnesses = mc.find_matrix_witness({"A": template}, constraints, condition=RealFormula.gt(x))

    assert witnesses is not None
    witness = witnesses["A"]
    assert witness[0, 1].as_rational() == 2
    assert witness.determinant().is_zero()
    assert witness @ witness == 5 * witness
    concrete = [[witness[i, j].eval_f64({}) for j in range(2)] for i in range(2)]
    assert np.linalg.eigvalsh(concrete) == pytest.approx([0.0, 5.0], abs=1e-12)


@pytest.mark.parametrize("size", [2, 3])
def test_matrix_frechet_realizes_to_the_entrywise_derivative(size: int) -> None:
    n = mc.Dimension.named("n")
    a, h = (mc.MatrixSymbol(name, n, n) for name in ("A", "H"))
    cubic = a @ a @ a
    tangent = sr.D(cubic, a, h)
    a_rows = [[2, 1, -1], [0, 3, 2], [1, 0, 4]]
    h_rows = [[1, -2, 0], [3, 0, 1], [2, 1, -1]]
    bindings = mc.MatrixBindings()
    bindings.define_dimension("n", size)
    bindings.bind(a, [row[:size] for row in a_rows[:size]])
    bindings.bind(h, [row[:size] for row in h_rows[:size]])
    concrete = sr.Matrix(bindings.evaluate(tangent))

    t = sr.Symbol("t")
    path = sr.Matrix(bindings.evaluate(a)) + t * sr.Matrix(bindings.evaluate(h))
    along_path = path @ path @ path
    assert concrete == sr.Matrix(
        [[sr.diff(along_path[i, j], t).subs(t, 0) for j in range(size)] for i in range(size)]
    )

    step = 1e-4
    base = np.array(a_rows, dtype=float)[:size, :size]
    direction = np.array(h_rows, dtype=float)[:size, :size]
    plus, minus = base + step * direction, base - step * direction
    finite_difference = (plus @ plus @ plus - minus @ minus @ minus) / (2 * step)
    numeric = [[entry.eval_f64({}) for entry in row] for row in concrete.to_list()]
    np.testing.assert_allclose(numeric, finite_difference, rtol=1e-8, atol=1e-7)


@pytest.mark.parametrize("size", [2, 3])
def test_loewner_certificate_agrees_with_concrete_gram_matrix(size: int) -> None:
    n = mc.Dimension.named("n")
    a = mc.MatrixSymbol("A", n, n, spd=True)
    h = mc.MatrixSymbol("H", n, n)
    upper = a + h.T @ h
    proof = mc.prove_loewner(a, upper)
    assert proof is not None
    assert mc.prove_loewner(upper, a) is None

    identity = [[int(i == j) for j in range(size)] for i in range(size)]
    rows = [[1, 2, 0], [0, 1, 1], [0, 0, 1]]
    bindings = mc.MatrixBindings()
    bindings.define_dimension("n", size)
    bindings.bind(a, identity)
    bindings.bind(h, [row[:size] for row in rows[:size]])
    difference = sr.Matrix(bindings.evaluate(upper - a))
    gram_factor = sr.Matrix(bindings.evaluate(h))
    assert difference == gram_factor.T @ gram_factor
    assert difference.determinant().as_rational() == 1
    concrete = [[difference[i, j].eval_f64({}) for j in range(size)] for i in range(size)]
    assert np.linalg.eigvalsh(concrete)[0] > 0


@pytest.mark.parametrize("size", [2, 3])
def test_weingarten_specialization_matches_concrete_haar_moments(size: int) -> None:
    n = sr.Symbol("n", positive=True)
    direct = [(0, 0), (1, 1)]
    crossed = [(0, 1), (1, 0)]

    # The row and column matchings are distinct, leaving the exchange class [2].
    orthogonal = mc.orthogonal_frame_moment(n, direct + crossed).subs(n, size)
    unitary = mc.unitary_frame_moment(n, direct, crossed).subs(n, size)
    assert orthogonal == lattice.orthogonal_weingarten([2]).evaluate(size)
    assert unitary == lattice.unitary_weingarten([2]).evaluate(size)
    assert orthogonal == lattice.orthogonal_haar_moment(size, direct + crossed)
    assert unitary == lattice.unitary_haar_moment(size, direct, crossed)
    assert orthogonal == Fraction(-1, size * (size - 1) * (size + 2))
    assert unitary == Fraction(-1, size * (size**2 - 1))
