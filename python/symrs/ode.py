"""Exact symbolic ordinary differential equation solvers."""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal, overload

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
    from ._symrs import SymbolLike

__all__ = [
    "CanonicalCoordinates",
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
    "SecondOrderOdeSolution",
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
        point and value. A homogeneous second-order initial-value problem
        also requires the key ``diff(y(x), x).subs({x: x0})`` with the
        derivative value at the same rational point ``x0``.
    constant : str, optional
        Name of the first-order integration constant; defaults to ``"C1"``.
    x, y : SymbolLike
        Independent and dependent symbols, respectively, in coefficient form.
    deriv_coeff : ExprLike
        Coefficient of the first derivative in coefficient form. With
        rational ``b`` and ``c``, this form supports ``y' + b*y + c = 0``;
        it also supports ``x*y' + b*y = 0`` for integer ``b``.
    remainder : ExprLike or Eq
        Remaining terms in coefficient form; for an ``Eq``, use its left side
        minus its right side.
    ic : tuple of (ExprLike, ExprLike), optional
        Initial point and value, both exact rationals, in coefficient form.

    Returns
    -------
    OdeSolution, SecondOrderOdeSolution, or NthOrderOdeSolution
        First-order solution for supported constant-coefficient or Euler
        equations, a homogeneous second-order solution with constant or
        Cauchy-Euler coefficients, or a solution for a supported higher-order
        constant-coefficient equation. The last case also covers supported
        inhomogeneous second-order equations; it accepts neither initial
        conditions nor a custom constant name.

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
        ic = _ode_initial_values(func, ics, order=1)[0] if ics is not None else None
        return solve_first_order_ode(x, y, coefficient, remainder, constant, ic)

    if constant is not None:
        raise NotImplementedError("dsolve constant is only supported for first-order equations")
    if order == 2 and independent.is_zero():
        return _dsolve_second_order_homogeneous(x, func, coefficients, ics)
    if ics is not None:
        raise NotImplementedError("initial conditions are not supported for this ODE family")
    name = func.function_name()
    assert name is not None
    return solve_nth_order_ode(coefficients, -independent, name, x)


def _dsolve_second_order_homogeneous(
    x: Expr, func: Expr, coefficients: list[Expr], ics: Mapping[Expr, ExprLike] | None
) -> SecondOrderOdeSolution:
    c, b, a = map(_exact_rational, coefficients)
    kind: Literal["constant", "cauchy_euler"] = "constant"
    if a is None or b is None:
        kind = "cauchy_euler"
        a = _constant_multiple(coefficients[2], x**2)
        b = _constant_multiple(coefficients[1], x)
    if a is None or b is None or c is None:
        raise NotImplementedError("second-order coefficients must be constant or Cauchy-Euler")
    if ics is None:
        return solve_second_order_ode(x, a, b, c, kind=kind)
    (point, value), (_, derivative) = _ode_initial_values(func, ics, order=2)
    x0, y0, dy0 = map(_exact_rational, (point, value, derivative))
    if x0 is None or y0 is None or dy0 is None:
        raise ValueError("second-order initial data must be exact unguarded rationals")
    return solve_second_order_ode_ivp(x, a, b, c, kind=kind, point=x0, value=y0, derivative=dy0)


def _ode_initial_values(
    func: Expr, ics: Mapping[Expr, ExprLike], *, order: int
) -> list[tuple[Expr, Expr]]:
    values = [
        (key, value)
        for key, value in _initial_items(ics, order)
        if key.function_name() == func.function_name()
    ]
    if len(values) != 1:
        raise ValueError("initial conditions must give one value of the dependent function")
    key, value = values[0]
    (point,) = _initial_arguments(key, func)
    data = [(point, E(value))]
    if order == 2:
        (x,) = func.function_args()
        derivative = func.derivative(x).subs({x: point})
        if derivative not in ics:
            raise ValueError("a second-order IVP requires a first derivative at the same point")
        data.append((point, E(ics[derivative])))
    return data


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
