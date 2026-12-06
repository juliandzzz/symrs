"""Equation-first differential solvers and their compatibility with coefficient calls."""

import pytest
import symrs as sr


def test_dsolve_first_order_solves_zero_form_with_named_constant() -> None:
    x, y = sr.symbols("x", "y")
    function = y(x)

    solution = sr.dsolve(sr.diff(function, x) + function, function, constant="K")

    assert isinstance(solution, sr.OdeSolution)
    assert solution.expr == sr.Symbol("K") * sr.exp(-x)
    assert solution.verify()


def test_dsolve_first_order_euler_with_rational_initial_value() -> None:
    x, y = sr.symbols("x", "y")
    function = y(x)
    equation = sr.Eq(x * sr.diff(function, x) + 2 * function, 0)

    solution = sr.dsolve(eq=equation, func=function, ics={y(2): 3})

    assert isinstance(solution, sr.OdeSolution)
    assert solution.initial_condition == (2, 3)
    assert solution.expr.subs({x: 2}).as_rational() == (3, 1)
    assert solution.singular_points == [0]
    assert solution.verify()


def test_dsolve_splits_factored_equation_and_nonzero_rhs() -> None:
    x, y = sr.symbols("x", "y")
    function = y(x)
    equation = sr.Eq(2 * (sr.diff(function, x) + function + 1), 8)

    solution = sr.dsolve(equation, function, ics={y(0): 3})

    assert isinstance(solution, sr.OdeSolution)
    assert solution.expr == 3
    assert solution.verify()


@pytest.mark.parametrize("euler", [False, True])
def test_dsolve_second_order_homogeneous_dispatch(euler: bool) -> None:
    x, y = sr.symbols("x", "y")
    function = y(x)
    derivative = sr.diff(function, x, 2)
    lhs = x**2 * derivative - 2 * function if euler else derivative + function

    solution = sr.dsolve(sr.Eq(lhs, 0), function)

    assert isinstance(solution, sr.SecondOrderOdeSolution)
    assert solution.verify()
    assert solution.residual.is_zero()


def test_dsolve_second_order_accepts_an_initial_jet_at_one_point() -> None:
    x, y = sr.symbols("x", "y")
    function = y(x)
    equation = sr.Eq(sr.diff(function, x, 2) + function, 0)
    derivative_at_zero = sr.diff(function, x).subs({x: 0})

    solution = sr.dsolve(equation, function, ics={y(0): 1, derivative_at_zero: 0})

    assert isinstance(solution, sr.SecondOrderOdeSolution)
    assert solution.initial_residuals is not None
    assert all(residual.is_zero() for residual in solution.initial_residuals)
    assert solution.verify()


def test_dsolve_third_order_fills_missing_lower_derivative_coefficients() -> None:
    x, y = sr.symbols("x", "y")
    function = y(x)

    solution = sr.dsolve(sr.Eq(sr.diff(function, x, 3), 6), function)

    assert isinstance(solution, sr.NthOrderOdeSolution)
    assert len(solution.homogeneous_basis) == 3
    assert sr.diff(solution.expr, x, 3) == 6


@pytest.mark.parametrize("initial_keywords", [False, True])
def test_pdsolve_transport_with_exponential_initial_profile(initial_keywords: bool) -> None:
    x, t, u = sr.symbols("x", "t", "u")
    function = u(x, t)
    equation = sr.Eq(sr.diff(function, t) + 2 * sr.diff(function, x) + 3 * function, 0)
    profile = 5 * sr.exp(7 * x)

    if initial_keywords:
        solution = sr.pdsolve(eq=equation, func=function, initial_time=0, initial_value=profile)
    else:
        solution = sr.pdsolve(equation, function, ics={u(x, 0): profile})

    assert solution.initial_condition == (0, profile)
    assert solution.expr == 5 * sr.exp(7 * x - 17 * t)
    assert solution.verify()


def test_pdsolve_rejects_nonzero_initial_time() -> None:
    x, t, u = sr.symbols("x", "t", "u")
    function = u(x, t)
    equation = sr.diff(function, t) + sr.diff(function, x)

    with pytest.raises(NotImplementedError, match="time zero"):
        sr.pdsolve(equation, function, ics={u(x, 1): 5})


def test_dsolve_rejects_nonlinear_dependence() -> None:
    x, y = sr.symbols("x", "y")
    function = y(x)

    with pytest.raises(NotImplementedError, match="linear in func"):
        sr.dsolve(sr.diff(function, x) + function**2, function)


def test_dsolve_does_not_discard_equation_domain_conditions() -> None:
    x, y = sr.symbols("x", "y")
    function = y(x)
    equation = (x / x) * sr.diff(function, x) + function

    with pytest.raises(NotImplementedError, match="source domain conditions"):
        sr.dsolve(equation, function)


def test_dsolve_preserves_all_legacy_positional_slots() -> None:
    solution = sr.dsolve("x", "y", 1, 0, "A", (0, 3))

    assert solution.expr == 3
    assert solution.initial_condition == (0, 3)


def test_pdsolve_preserves_legacy_coefficient_keywords() -> None:
    x, t, u = sr.symbols("x", "t", "u")

    solution = sr.pdsolve(
        x=x,
        t=t,
        u=u,
        spatial_coeff=2,
        temporal_coeff=1,
        remainder=3 * u,
        initial_amplitude=5,
        spatial_rate=7,
    )

    assert solution.expr == 5 * sr.exp(7 * x - 17 * t)
    assert solution.verify()
