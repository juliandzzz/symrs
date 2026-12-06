"""Exact algebraic extensions and second-order/system ODE bindings."""

from fractions import Fraction

import pytest
import symrs as sr

sp = pytest.importorskip("sympy")


def sympy_fraction(value):
    return sp.Rational(value.numerator, value.denominator)


def assert_sympy_zero(expression):
    assert sp.simplify(sr.to_sympy(expression)) == 0


def test_algebraic_root_certifies_sqrt_two_interval_and_approximation():
    root = sr.AlgebraicRoot([-2, 0, 1], 1)
    assert root.index == 1
    assert root.minimal_polynomial == [Fraction(-2), Fraction(0), Fraction(1)]

    lower, upper = root.interval
    assert sympy_fraction(lower) < sp.sqrt(2) < sympy_fraction(upper)

    approximation = root.approx(digits=60)
    assert isinstance(approximation, sr.Float)
    assert approximation.decimal_digits == 60
    numerator, denominator = approximation.as_rational()
    error = abs(sp.Rational(numerator, denominator) - sp.sqrt(2))
    assert error < sp.Rational(1, 10**60)
    assert float(root) == pytest.approx(float(sp.sqrt(2)), rel=1e-15)


def test_algebraic_root_isolates_the_real_cube_root_of_two():
    root = sr.AlgebraicRoot([-2, 0, 0, 1], 0)
    t = sp.Symbol("t")
    expected = sp.Poly(t**3 - 2, t).real_roots()[0]
    lower, upper = root.interval
    assert sympy_fraction(lower) < expected < sympy_fraction(upper)
    approximation = root.approx(digits=50)
    numerator, denominator = approximation.as_rational()
    assert abs(sp.Rational(numerator, denominator) - expected) < sp.Rational(1, 10**50)
    assert "Root(" in str(root.to_expr())


def test_algebraic_extension_from_root_and_coefficients():
    root = sr.AlgebraicRoot([-2, 0, 1], 1)
    extension = sr.AlgebraicExtension.from_root(root)
    assert extension.degree == 2
    assert extension.generator == root.to_expr()
    assert extension.minimal_polynomial == [Fraction(-2), Fraction(0), Fraction(1)]

    constructed = sr.AlgebraicExtension([-2, 0, 1], sr.func("sqrt", 2))
    assert constructed.degree == extension.degree
    assert constructed.minimal_polynomial == extension.minimal_polynomial

    quadratic = sr.AlgebraicExtension.sqrt(2)
    assert quadratic.degree == 2
    assert quadratic.generator == sr.func("sqrt", 2)


def test_factor_quadratic_over_sqrt_two():
    x = sr.Symbol("x")
    extension = sr.AlgebraicExtension.sqrt(2)
    factored = sr.factor_with_extensions(x**2 - 2, [extension])

    sx = sp.Symbol("x")
    converted = sr.to_sympy(factored)
    assert sp.simplify(converted - (sx**2 - 2)) == 0
    assert sp.simplify(converted - (sx - sp.sqrt(2)) * (sx + sp.sqrt(2))) == 0


def test_factor_quartic_over_sqrt_two_and_sqrt_three():
    x = sr.Symbol("x")
    input_expression = (x**2 - 2) * (x**2 - 3)
    factored = sr.factor_with_extensions(
        input_expression,
        [sr.func("sqrt", 2), sr.func("sqrt", 3)],
    )

    sx = sp.Symbol("x")
    converted = sr.to_sympy(factored)
    assert sp.simplify(converted - sp.expand((sx**2 - 2) * (sx**2 - 3))) == 0
    assert converted.has(sp.sqrt(2), sp.sqrt(3))
    for point in (-1.25, 0.5, 2.5):
        actual = complex(factored.evaluate({x: point}))
        assert actual.imag == 0
        expected = complex(input_expression.evaluate({x: point}))
        assert expected.imag == 0
        assert actual.real == pytest.approx(expected.real, rel=1e-12)


def test_factor_cubic_root_of_two_field():
    t = sr.Symbol("t")
    root = sr.AlgebraicRoot([-2, 0, 0, 1], 0)
    extension = sr.AlgebraicExtension.from_root(root)
    factored = sr.factor_with_extensions(t**3 - 2, [extension])
    rendered = str(factored)
    assert rendered.count("Root(") == 3
    assert "t - Root(" in rendered
    assert "t*Root(" in rendered or "t^2" in rendered


def test_extension_failures_are_meaningful():
    x = sr.Symbol("x")
    with pytest.raises(ValueError, match="outside the"):
        sr.AlgebraicRoot([-2, 0, 1], 2)
    with pytest.raises(ValueError, match="reducible"):
        sr.AlgebraicRoot([-1, 0, 1], 0)
    with pytest.raises(ValueError):
        sr.AlgebraicExtension([-2, 0, 1], 3)
    with pytest.raises(ValueError, match="positive"):
        sr.AlgebraicExtension.sqrt(-2)
    with pytest.raises(ValueError, match="not a polynomial"):
        sr.factor_with_extensions(sr.func("sin", x), [])
    with pytest.raises(ValueError, match="unsupported extension label"):
        sr.factor_with_extensions(x**2 - 2, [sr.func("sin", 2)])
    with pytest.raises(TypeError, match="extensions must be"):
        sr.factor_with_extensions(x**2 - 2, [object()])


def test_euler_first_order_equation_succeeds_cleanly():
    x, y = sr.Symbol("x"), sr.Symbol("y")
    solution = sr.dsolve(x, y, x, y)
    assert isinstance(solution, sr.OdeSolution)
    assert sp.simplify(sr.to_sympy(solution.expr) - sp.Symbol("C1") / sp.Symbol("x")) == 0
    assert solution.verify()
    assert sr.to_sympy(solution.residual.without_conditions()) == 0
    assert solution.singular_points == [0]
    assert "x != 0" in solution.domain_conditions


def test_second_order_general_solution_matches_sympy():
    x = sr.Symbol("x")
    solution = sr.solve_second_order_ode(x, 1, 0, -2)
    assert isinstance(solution, sr.SecondOrderOdeSolution)
    assert solution.verify()
    assert solution.initial_residuals is None

    sx = sp.Symbol("x")
    converted = sr.to_sympy(solution.expr)
    assert sp.simplify(converted.diff(sx, 2) - 2 * converted) == 0
    assert sp.simplify(sr.to_sympy(solution.residual)) == 0


def test_second_order_ivp_matches_initial_jet():
    x = sr.Symbol("x")
    solution = sr.solve_second_order_ode_ivp(
        x, 1, 0, -2, point=0, value=3, derivative=1
    )
    assert solution.verify()
    assert solution.initial_residuals == [sr.Expr(0), sr.Expr(0)]

    sx = sp.Symbol("x")
    converted = sr.to_sympy(solution.expr)
    assert sp.simplify(converted.subs(sx, 0) - 3) == 0
    assert sp.simplify(converted.diff(sx).subs(sx, 0) - 1) == 0


def test_second_order_residuals_lists_equation_and_initial_jets():
    x = sr.Symbol("x")
    general = sr.solve_second_order_ode(x, 1, 0, -2)
    assert len(general.residuals) == 1
    assert general.residuals[0] == 0

    ivp = sr.solve_second_order_ode_ivp(
        x, 1, 0, -2, point=0, value=3, derivative=1
    )
    assert len(ivp.residuals) == 3
    assert all(residual == 0 for residual in ivp.residuals)
    assert ivp.residuals[0] == ivp.residual
    assert ivp.residuals[1:] == ivp.initial_residuals


def test_second_order_polynomial_forcing_is_exact():
    x = sr.Symbol("x")
    solution = sr.solve_second_order_ode_ivp(
        x,
        1,
        0,
        0,
        point=0,
        value=0,
        derivative=0,
        forcing=[{"polynomial": [2, 6, 12]}],
    )
    assert solution.expr == x**2 + x**3 + x**4
    assert solution.verify()


def test_second_order_cauchy_euler_domain_and_residual():
    x = sr.Symbol("x")
    solution = sr.solve_second_order_ode_ivp(
        x, 1, 3, 3, kind="cauchy_euler", point=3, value=-2, derivative=1
    )
    assert solution.verify()
    assert "x > 0" in solution.domain_conditions or any(
        "positive" in condition for condition in solution.domain_conditions
    )

    sx = sp.Symbol("x")
    converted = sr.to_sympy(solution.expr)
    residual = sx**2 * converted.diff(sx, 2) + 3 * sx * converted.diff(sx) + 3 * converted
    assert sp.simplify(residual) == 0


def test_second_order_failures_are_distinct():
    x = sr.Symbol("x")
    with pytest.raises(ValueError, match="leading"):
        sr.solve_second_order_ode(x, 0, 1, 1)
    with pytest.raises(ValueError, match="kind"):
        sr.solve_second_order_ode(x, 1, 1, 1, kind="bogus")
    with pytest.raises(ValueError, match="forcing"):
        sr.solve_second_order_ode_ivp(
            x, 1, 1, 1, point=0, value=0, derivative=0, forcing=[{"bad": [1]}]
        )
    with pytest.raises(ValueError, match="positive"):
        sr.solve_second_order_ode_ivp(
            x, 1, 3, 3, kind="cauchy_euler", point=-1, value=0, derivative=0
        )


def test_linear_ode_system_certifies_two_by_two_solution():
    x = sr.Symbol("x")
    solution = sr.solve_linear_ode_system([[0, 2], [1, 0]], x, 0, [2, 3])
    assert isinstance(solution, sr.LinearOdeSystemSolution)
    assert len(solution.exprs) == 2
    assert solution.residuals == [sr.Expr(0), sr.Expr(0)]
    assert solution.verify()

    sx = sp.Symbol("x")
    converted = [sr.to_sympy(component) for component in solution.exprs]
    matrix = sp.Matrix([[0, 2], [1, 0]])
    vector = sp.Matrix(converted)
    residual = vector.diff(sx) - matrix * vector
    assert all(sp.simplify(entry) == 0 for entry in residual)


def test_linear_ode_system_defective_block_and_errors():
    x = sr.Symbol("x")
    solution = sr.solve_linear_ode_system(
        [[3, 1], [-1, 1]], x, Fraction(7, 5), [2, 3]
    )
    assert solution.verify()

    sx = sp.Symbol("x")
    converted = [sr.to_sympy(component) for component in solution.exprs]
    matrix = sp.Matrix([[3, 1], [-1, 1]])
    vector = sp.Matrix(converted)
    residual = vector.diff(sx) - matrix * vector
    assert all(sp.simplify(entry) == 0 for entry in residual)
    assert [sp.simplify(component.subs(sx, Fraction(7, 5))) for component in converted] == [2, 3]

    with pytest.raises(ValueError, match="square matrix"):
        sr.solve_linear_ode_system([[1, 0]], x, 0, [1])
    with pytest.raises(ValueError, match="square matrix"):
        sr.solve_linear_ode_system([[1]], x, 0, [1, 2])
    with pytest.raises(OverflowError, match="dimension"):
        sr.solve_linear_ode_system([[0] * 17 for _ in range(17)], x, 0, [0] * 17)