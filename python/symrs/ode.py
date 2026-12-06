"""Symbolic differential equations, differential algebra, and exterior differential systems."""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from typing import TYPE_CHECKING, Any, overload

from ._symrs import (
    CanonicalCoordinates,
    KovacicResult,
    KovacicSolution,
    LieFirstIntegral,
    LieQuadrature,
    LieReduction,
    LinearOdeSystemSolution,
    NthOrderOdeSolution,
    OdePowerSeriesSolution,
    OdeSolution,
    PointSymmetry,
    SecondOrderOdeSolution,
    _linear_de_coefficients,
    _solve_second_order_equation,
    first_integral_from_symmetry,
    first_order_point_symmetries,
    reduce_second_order_lie,
    second_order_point_symmetries,
    solve_first_order_lie,
    solve_first_order_ode,
    solve_kovacic,
    solve_linear_ode_system,
    solve_nth_order_ode,
    solve_ode_power_series,
    solve_second_order_ode,
    solve_second_order_ode_ivp,
    symbol,
)
from .core import E, Expr, ExprLike
from .formula import Eq

if TYPE_CHECKING:
    from ._math_ext_stubs import (
        CartanReport,
        CharacteristicSet,
        DifferentialComponent,
        DifferentialRing,
        ExteriorDifferentialSystem,
        PolarSpace,
        PolynomialForm,
        characteristic_set,
        decompose,
    )
    from ._symrs import SymbolLike
else:
    from ._symrs import (
        CartanReport,
        CharacteristicSet,
        DifferentialComponent,
        DifferentialRing,
        ExteriorDifferentialSystem,
        PolarSpace,
        PolynomialForm,
        characteristic_set,
        decompose,
    )

__all__ = [
    "CanonicalCoordinates",
    "CartanReport",
    "CharacteristicSet",
    "DifferentialComponent",
    "DifferentialRing",
    "ExteriorDifferentialSystem",
    "KovacicResult",
    "KovacicSolution",
    "LieFirstIntegral",
    "LieQuadrature",
    "LieReduction",
    "LinearOdeSystemSolution",
    "NthOrderOdeSolution",
    "OdePowerSeriesSolution",
    "OdeSolution",
    "PointSymmetry",
    "PolarSpace",
    "PolynomialForm",
    "SecondOrderOdeSolution",
    "characteristic_set",
    "decompose",
    "dsolve",
    "first_integral_from_symmetry",
    "first_order_point_symmetries",
    "reduce_second_order_lie",
    "second_order_point_symmetries",
    "solve_first_order_lie",
    "solve_first_order_ode",
    "solve_kovacic",
    "solve_linear_ode_system",
    "solve_nth_order_ode",
    "solve_ode_power_series",
    "solve_second_order_ode",
    "solve_second_order_ode_ivp",
]


@overload
def dsolve(
    eq: ExprLike | Eq,
    func: Expr,
    *,
    ics: Mapping[Expr, ExprLike] | None = None,
    constant: str | None = None,
) -> OdeSolution | SecondOrderOdeSolution | NthOrderOdeSolution:
    """Solve a supported linear ODE given an equation and an applied function."""
    ...


@overload
def dsolve(
    x: SymbolLike,
    y: SymbolLike,
    deriv_coeff: ExprLike,
    remainder: ExprLike | Eq,
    constant: str = "C1",
    ic: tuple[ExprLike, ExprLike] | None = None,
) -> OdeSolution:
    """Solve a first-order ODE given its derivative coefficient and remaining terms."""
    ...


def dsolve(*args: Any, **kwargs: Any) -> OdeSolution | SecondOrderOdeSolution | NthOrderOdeSolution:
    """Solve a supported linear ordinary differential equation.

    Pass an equation and an applied function, or give the coefficients of a
    first-order equation as ``dsolve(x, y, deriv_coeff, remainder, constant, ic)``.

    Parameters
    ----------
    eq : ExprLike or Eq
        Equation to solve; a bare expression is taken to equal zero.
    func : Expr
        Dependent function applied to one independent symbol, such as ``y(x)``.
    ics : mapping of Expr to ExprLike, optional
        Initial conditions such as ``{y(0): 2}``, with an exact rational
        point and value. Second-order problems can also take a first derivative
        at the same point (use ``diff(y(x), x).subs({x: x0})``), or two values
        at distinct rational points when the boundary system can be certified.
    constant : str, optional
        Name of the first-order integration constant; defaults to ``"C1"``.
    x, y : SymbolLike
        Independent and dependent symbols, respectively, in coefficient form.
    deriv_coeff : ExprLike
        Coefficient of the first derivative in coefficient form. With
        rational ``b`` and rational polynomial ``p``, this form supports
        ``y' + b*y = p(x)``; it also supports ``x*y' + b*y = 0`` for integer ``b``.
    remainder : ExprLike or Eq
        Remaining terms in coefficient form; for an ``Eq``, use its left side
        minus its right side.
    ic : tuple of (ExprLike, ExprLike), optional
        Initial point and value, both exact rationals, in coefficient form.

    Returns
    -------
    OdeSolution, SecondOrderOdeSolution, or NthOrderOdeSolution
        A first-order solution for constant-coefficient or Euler equations; a
        second-order constant, Cauchy-Euler, or Bessel solution for supported
        coefficients, forcing, and data; or a higher-order solution for a
        supported constant-coefficient equation without extra conditions.

    Examples
    --------
    >>> from symrs import diff, dsolve, exp, symbols
    >>> x, y = symbols("x", "y")
    >>> f = y(x)
    >>> solution = dsolve(diff(f, x) + f, f, constant="K")
    >>> solution.expr == symbols("K") * exp(-x)
    True
    >>> solution.verify()
    True
    """
    if {"eq", "func", "ics"} & kwargs.keys() or (
        len(args) == 2 and not ({"deriv_coeff", "remainder"} & kwargs.keys())
    ):
        return _dsolve_equation(*args, **kwargs)
    return solve_first_order_ode(*args, **kwargs)


def _dsolve_equation(
    eq: ExprLike | Eq,
    func: Expr,
    *,
    ics: Mapping[Expr, ExprLike] | None = None,
    constant: str | None = None,
) -> OdeSolution | SecondOrderOdeSolution | NthOrderOdeSolution:
    linear, derivatives, independent = _linear_de_coefficients(
        eq.as_expr() if isinstance(eq, Eq) else E(eq), func
    )
    variables = func.function_args()
    if len(variables) != 1:
        raise ValueError("dsolve expects a function of one independent symbol")
    if not derivatives:
        raise ValueError("dsolve requires at least one derivative of func")
    x = variables[0]
    order = max(order for _, order in derivatives)
    coefficients = [linear, *(derivatives.get((0, k), E(0)) for k in range(1, order + 1))]
    if order == 1:
        coefficient = coefficients[1]
        scale = _exact_rational(coefficient)
        if scale is None:
            scale = _constant_multiple(coefficient, x)
        constant = "C1" if constant is None else constant
        y = _dependent_symbol(func, linear, independent, coefficient, constant=constant)
        remainder = linear * y + independent
        if scale is not None:
            coefficient, remainder = coefficient / scale, remainder / scale
        ic = _first_order_data(func, ics) if ics is not None else None
        return solve_first_order_ode(x, y, coefficient, remainder, constant, ic)

    if constant is not None:
        raise NotImplementedError("dsolve constant is only supported for first-order equations")
    name = func.function_name()
    assert name is not None
    if order == 2 and (
        ics is not None
        or independent.is_zero()
        or any(_exact_rational(coefficient) is None for coefficient in coefficients)
    ):
        data = _second_order_data(func, ics) if ics is not None else None
        return _solve_second_order_equation(x, name, coefficients, -independent, data)
    if ics is not None:
        raise NotImplementedError("initial conditions are not supported for this ODE family")
    return solve_nth_order_ode(coefficients, -independent, name, x)


def _first_order_data(func: Expr, ics: Mapping[Expr, ExprLike]) -> tuple[Expr, Expr]:
    ((key, value),) = _initial_items(ics, 1)
    (point,) = _initial_arguments(key, func)
    return point, E(value)


def _second_order_data(
    func: Expr, ics: Mapping[Expr, ExprLike]
) -> tuple[Expr, Expr, Expr, Expr, bool]:
    items = _initial_items(ics, 2)
    values = [(key, value) for key, value in items if key.function_name() == func.function_name()]
    if not values:
        raise ValueError("initial conditions must give a value of the dependent function")
    key, value = values[0]
    (point,) = _initial_arguments(key, func)
    if len(values) == 2:
        second_key, second_value = values[1]
        (second_point,) = _initial_arguments(second_key, func)
        return point, E(value), second_point, E(second_value), False
    (x,) = func.function_args()
    derivative = func.derivative(x).subs({x: point})
    if derivative not in ics:
        raise ValueError("a second-order IVP requires a first derivative at the same point")
    return point, E(value), point, E(ics[derivative]), True


def _initial_items(ics: Mapping[Expr, ExprLike], size: int) -> list[tuple[Expr, ExprLike]]:
    if not isinstance(ics, Mapping):
        raise TypeError("ics must be a mapping from initial-condition expressions to values")
    if len(ics) != size:
        raise ValueError(f"expected {size} initial condition(s)")
    items = list(ics.items())
    if any(not isinstance(key, Expr) for key, _ in items):
        raise TypeError("initial-condition keys must be expressions")
    return items


def _initial_arguments(key: Expr, func: Expr) -> list[Expr]:
    arguments = key.function_args()
    if key.function_name() != func.function_name() or len(arguments) != len(func.function_args()):
        raise ValueError("initial-condition key must use the dependent function")
    return arguments


def _dependent_symbol(func: Expr, *parts: Expr, constant: str | None = None) -> Expr:
    name = func.function_name()
    assert name is not None
    used = {value for part in (func, *parts) for value in part.free_symbols()}
    placeholder = symbol(name)
    while placeholder in used or placeholder.symbol_name() == constant:
        name = f"_{name}"
        placeholder = symbol(name)
    return placeholder


def _constant_multiple(expr: Expr, basis: Expr) -> Fraction | None:
    if expr == E(0):
        return Fraction(0)
    if expr == basis:
        return Fraction(1)
    if expr.kind() == "mul":
        factors = expr.operands()
        if len(factors) == 2 and basis in factors:
            factor = factors[1 - factors.index(basis)]
            ratio = _exact_rational(factor)
            if ratio is not None and expr == ratio * basis:
                return ratio
    return None


def _exact_rational(expr: Expr) -> Fraction | None:
    value = expr.as_rational()
    if value is not None:
        ratio = Fraction(*value)
        if expr == E(ratio):
            return ratio
    return None
