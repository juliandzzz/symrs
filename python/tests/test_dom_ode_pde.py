"""Python contracts and exact certificates for the extended ODE and PDE APIs."""

from __future__ import annotations

from fractions import Fraction
from typing import Literal

import pytest
from symrs import E, Symbol, ode, pde


def test_dsolve_forced_equation_selects_basis_or_boundary_solution() -> None:
    x, y = Symbol("x"), Symbol("y")
    function = y(x)
    equation = function.diff(x, 2) - 2

    general = ode.dsolve(equation, function)
    assert isinstance(general, ode.NthOrderOdeSolution)
    assert len(general.homogeneous_basis) == 2
    assert general.expr.diff(x, 2) == 2

    fitted = ode.dsolve(eq=equation, func=function, ics={y(0): 0, y(1): 1})
    assert isinstance(fitted, ode.SecondOrderOdeSolution)
    assert fitted.expr == x**2
    assert fitted.verify()


def test_dsolve_rejects_mismatched_data_and_constants() -> None:
    x, y = Symbol("x"), Symbol("y")
    function = y(x)
    second = function.diff(x, 2)
    with pytest.raises(ValueError, match="expected 2 initial condition"):
        ode.dsolve(second, function, ics={y(0): 1})
    with pytest.raises(ValueError, match="first derivative at the same point"):
        ode.dsolve(second, function, ics={y(0): 1, function.diff(x).subs({x: 1}): 0})
    with pytest.raises(NotImplementedError, match="constant is only supported"):
        ode.dsolve(second, function, constant="K")
    with pytest.raises(NotImplementedError, match="initial conditions are not supported"):
        ode.dsolve(function.diff(x, 3), function, ics={y(0): 0})


def test_kovacic_rational_case_returns_a_certified_gauge() -> None:
    result = ode.kovacic("2", 0, "x")

    assert isinstance(result, ode.KovacicResult)
    assert result.is_liouvillian
    solution = result.solution
    assert isinstance(solution, ode.KovacicSolution)
    assert solution.case == 1
    assert solution.symmetric_power is None
    assert solution.variable == Symbol("x")
    assert solution.gauge_logarithmic_derivative == E(-1)
    assert solution.domain_conditions == []
    constant, leading = solution.riccati_polynomial()
    assert leading == E(1)
    assert (constant**2 - 1).is_zero()
    assert solution.verify()


def test_kovacic_quadratic_case_retains_the_pole_guard() -> None:
    x = Symbol("x")
    result = ode.kovacic(0, -1 / x + Fraction(3, 16) / x**2, x)

    solution = result.solution
    assert result.is_liouvillian
    assert solution is not None
    assert solution.case == 2
    assert solution.symmetric_power is None
    assert "x != 0" in solution.domain_conditions
    coefficients = solution.riccati_polynomial()
    assert len(coefficients) == 3
    assert coefficients[-1] == E(1)
    assert solution.verify()


@pytest.mark.parametrize(("exponent_denominator", "power"), [(3, 4), (4, 6)])
def test_kovacic_finite_case_reports_its_symmetric_power(
    exponent_denominator: int, power: int
) -> None:
    x = Symbol("x")
    crossing = (Fraction(1, exponent_denominator**2) + 1 - Fraction(1, 4) - Fraction(1, 9)) / 4
    b = Fraction(3, 16) / x**2 + Fraction(2, 9) / (x - 1) ** 2 - crossing / (x * (x - 1))

    solution = ode.kovacic(0, b, x).solution

    assert solution is not None
    assert solution.case == 3
    assert solution.symmetric_power == power
    assert len(solution.riccati_polynomial()) == power + 1
    assert solution.verify()


def test_kovacic_distinguishes_airy_from_invalid_input() -> None:
    airy = ode.kovacic(0, "-x", "x")

    assert not airy.is_liouvillian
    assert airy.solution is None
    with pytest.raises(ValueError, match="rational functions in the independent variable"):
        ode.kovacic(0, "parameter", "x")


def test_first_order_lie_search_finds_an_exact_local_primitive() -> None:
    x, y = Symbol("x"), Symbol("y")
    omega = 1 + (y - x) ** 2

    integral = ode.lie_solve(omega, x, y, degree=0)

    assert isinstance(integral, ode.LieFirstIntegral)
    assert isinstance(integral.symmetry, ode.PointSymmetry)
    assert isinstance(integral.quadrature, ode.LieQuadrature)
    assert integral.quadrature.variables == (x, y)
    assert integral.primitive_error is None
    primitive = integral.primitive
    assert primitive is not None
    assert (primitive - x - 1 / (y - x)).cancel().is_zero()
    dx, dy = integral.quadrature.coefficients
    assert (dx - primitive.diff(x)).cancel().is_zero()
    assert (dy - primitive.diff(y)).cancel().is_zero()


def test_first_order_lie_uses_the_supplied_rational_ansatz() -> None:
    x, y = Symbol("x"), Symbol("y")
    omega = -x / y

    assert ode.first_order_point_symmetries(omega, x, y, degree=0) == []
    (generator,) = ode.first_order_point_symmetries(omega, x, y, degree=0, denominator=y)
    assert generator.xi.is_zero()
    assert (generator.eta - 1 / y).cancel().is_zero()
    integral = ode.lie_solve(omega, x, y, degree=0, denominator=y)
    dx, dy = integral.quadrature.coefficients
    assert (dx - x).cancel().is_zero()
    assert (dy - y).cancel().is_zero()
    with pytest.raises(ValueError, match="nonzero polynomial"):
        ode.first_order_point_symmetries(omega, x, y, denominator=0)


def test_lie_first_integral_retains_quadrature_without_primitive() -> None:
    x, y = Symbol("x"), Symbol("y")
    omega = 2 + (y - x) ** 5 + (y - x)
    generator = ode.PointSymmetry(xi=1, eta="1")

    integral = ode.first_integral_from_symmetry(omega, x, y, generator.xi, generator.eta)

    assert integral.primitive is None
    assert integral.primitive_error
    dx, dy = integral.quadrature.coefficients
    assert (dx.diff(y) - dy.diff(x)).cancel().is_zero()
    assert (dx + omega * dy).cancel().is_zero()


def test_lie_first_integral_rejects_tangent_generator() -> None:
    with pytest.raises(ValueError, match="vanishes identically"):
        ode.first_integral_from_symmetry("y", "x", "y", 1, "y")


def test_second_order_lie_search_and_translation_reduction() -> None:
    (generator,) = ode.second_order_point_symmetries("x + p^2", "x", "y", "p", degree=0)
    assert (generator.xi, generator.eta) == (E(0), E(1))

    reduction = ode.reduce_second_order_lie("x + p^2", "x", "y", "p", generator.xi, generator.eta)

    assert isinstance(reduction, ode.LieReduction)
    r, s = reduction.coordinates.variables
    assert reduction.coordinates.forward == (Symbol("x"), Symbol("y"))
    assert reduction.coordinates.inverse == (r, s)
    assert reduction.right_hand_side == r + reduction.velocity**2


def test_second_order_lie_uses_the_supplied_rational_ansatz() -> None:
    (generator,) = ode.second_order_point_symmetries(
        "-(p^2 + x)/y", "x", "y", "p", degree=0, denominator="y"
    )

    assert generator.xi.is_zero()
    assert (generator.eta - E("1/y")).cancel().is_zero()


def test_second_order_lie_certifies_the_supplied_canonical_chart() -> None:
    rhs = "-2*p/x - x^2*p^3*y"
    coordinates = ode.CanonicalCoordinates(("r", "s"), ("y", "-1/x"), ("-1/s", "r"))

    reduction = ode.reduce_second_order_lie(rhs, "x", "y", "p", "x^2", 0, coordinates)

    assert isinstance(reduction.coordinates, ode.CanonicalCoordinates)
    assert reduction.coordinates.variables == (Symbol("r"), Symbol("s"))
    assert reduction.coordinates.forward == (E("y"), E("-1/x"))
    assert reduction.coordinates.inverse == (E("-1/s"), E("r"))
    assert (reduction.right_hand_side - E("r")).cancel().is_zero()
    assert reduction.domain_conditions
    with pytest.raises(ValueError, match="canonical coordinates and their inverse"):
        ode.reduce_second_order_lie(rhs, "x", "y", "p", "x^2", 0)


def test_noether_time_translation_certifies_the_off_shell_identity() -> None:
    jet = pde.JetSpace(Symbol("z"), "s", "phi")
    u, ut, ux = jet.coordinate("u"), jet.coordinate("t"), jet.coordinate("x")
    mass = Symbol("m_sq")
    lagrangian = (ut**2 - ux**2 - mass * u**2) / 2

    current = pde.noether_conservation_law(jet, lagrangian, pde.LiePointSymmetry(0, 1, 0))

    assert isinstance(current, pde.NoetherCurrent)
    assert jet.coordinate("xt") == Symbol("phi_xt")
    assert jet.total_derivative(ut, "x") == jet.coordinate("xt")
    assert (current.density + (ut**2 + ux**2 + mass * u**2) / 2).expand().is_zero()
    assert current.flux == ut * ux
    assert current.characteristic == -ut
    expected_euler_lagrange = jet.coordinate("xx") - jet.coordinate("tt") - mass * u
    assert (current.euler_lagrange - expected_euler_lagrange).expand().is_zero()
    divergence = jet.total_derivative(current.density, "t") + jet.total_derivative(
        current.flux, "x"
    )
    assert (divergence + current.characteristic * current.euler_lagrange).expand().is_zero()
    assert current.domain_conditions == []


def test_noether_divergence_symmetry_checks_time_then_space_boundary_flux() -> None:
    jet = pde.JetSpace("x", "t", "u")
    x, t = Symbol("x"), Symbol("t")
    u, ut, ux = jet.coordinate("u"), jet.coordinate("t"), jet.coordinate("x")
    lagrangian = (ut**2 - ux**2) / 2 + ut + 2 * ux
    dilation = pde.LiePointSymmetry(x, t, 0)

    current = pde.noether_conservation_law(jet, lagrangian, dilation, boundary_flux=[u, 2 * u])

    q = -x * ux - t * ut
    assert (current.density - (t * lagrangian + q * (ut + 1) - u)).expand().is_zero()
    assert (current.flux - (x * lagrangian + q * (2 - ux) - 2 * u)).expand().is_zero()
    with pytest.raises(ValueError, match="Noether variational symmetry"):
        pde.noether_conservation_law(jet, lagrangian, dilation, boundary_flux=[2 * u, u])


def test_noether_reports_nonzero_guard_from_exact_differentiation() -> None:
    jet = pde.JetSpace("x", "t", "u")
    ut = jet.coordinate("t")
    current = pde.noether_conservation_law(jet, ut ** Fraction(1, 2), pde.LiePointSymmetry(0, 1, 0))

    assert (None, [ut]) in current.domain_conditions


def test_hirota_derivative_uses_time_then_space_orders_and_left_minus_right() -> None:
    x, t = Symbol("x"), Symbol("t")
    f, g = t**2 * x**3, t * x

    assert pde.hirota_d(f, g, t, x, 0, 0) == f * g
    assert pde.hirota_d(f, g, t, x, 2, 3) == 24 * t * x
    assert pde.hirota_d(g, f, t, x, 2, 3) == -24 * t * x


def test_exponential_term_preserves_exact_amplitude_and_phase() -> None:
    term = pde.ExponentialTerm("2/3", Fraction(3, 5), E("-1/4"))

    assert term.amplitude == Fraction(2, 3)
    assert term.phase == (Fraction(3, 5), Fraction(-1, 4))
    assert term.to_expr("x", Symbol("t")) == E("(2/3)*exp(3*x/5 - t/4)")
    with pytest.raises(TypeError, match="exact rational"):
        pde.ExponentialTerm(1, "k", 0)


@pytest.mark.parametrize(
    ("equation", "wave1", "wave2", "interaction", "uncoupled_residual"),
    [
        ("kdv", (2, 1, -1), (3, 2, -8), (Fraction(2, 3), 3, -9), -72),
        (
            "boussinesq",
            (1, Fraction(3, 5), Fraction(12, 25)),
            (1, Fraction(4, 5), Fraction(12, 25)),
            (Fraction(1, 73), Fraction(7, 5), Fraction(24, 25)),
            Fraction(-48, 625),
        ),
    ],
)
def test_soliton_tau_cancels_the_bilinear_interaction(
    equation: Literal["kdv", "boussinesq"],
    wave1: tuple[int, int | Fraction, int | Fraction],
    wave2: tuple[int, int | Fraction, int | Fraction],
    interaction: tuple[Fraction, int | Fraction, int | Fraction],
    uncoupled_residual: int | Fraction,
) -> None:
    first, second = pde.ExponentialTerm(*wave1), pde.ExponentialTerm(*wave2)

    one = pde.soliton_one(equation, first)
    two = pde.soliton_two(equation, first, second)

    assert [(term.amplitude, *term.phase) for term in one] == [(1, 0, 0), wave1]
    assert [(term.amplitude, *term.phase) for term in two] == [(1, 0, 0), wave1, wave2, interaction]
    assert pde.soliton_bilinear_residual(equation, one) == []
    assert pde.soliton_bilinear_residual(equation, two) == []
    (residual,) = pde.soliton_bilinear_residual(equation, tuple(two[:3]))
    assert residual.amplitude == uncoupled_residual
    assert residual.phase == interaction[1:]


def test_soliton_construction_rejects_invalid_waves_and_equation() -> None:
    wave = pde.ExponentialTerm(1, 1, -1)
    with pytest.raises(ValueError, match="dispersion relation"):
        pde.soliton_one("kdv", pde.ExponentialTerm(1, 1, 1))
    with pytest.raises(ValueError, match="sum wave vector is resonant"):
        pde.soliton_two("kdv", wave, pde.ExponentialTerm(1, -1, 1))
    with pytest.raises(ValueError, match="equation must be 'kdv' or 'boussinesq'"):
        pde.soliton_one("unsupported", wave)  # ty: ignore[invalid-argument-type]
