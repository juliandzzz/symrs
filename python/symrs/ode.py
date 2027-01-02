"""Symbolic differential equations, differential algebra, and exterior differential systems."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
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
    _dsolve_equation,
    _solve_first_order_ode,
    _solve_nth_order_ode,
    _solve_second_order_ode,
    _solve_second_order_ode_ivp,
    dsolve_system,
    first_integral_from_symmetry,
    first_order_point_symmetries,
    kovacic,
    lie_solve,
    ode_series,
    reduce_second_order_lie,
    second_order_point_symmetries,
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
        MoserReduction,
        PolarSpace,
        PolynomialForm,
        RosenfeldGroebner,
        ThomasDecomposition,
        characteristic_set,
        decompose,
        moser_reduce,
        rifsimp,
        rosenfeld_groebner,
        super_reduce,
    )
    from ._symrs import ExprLike as _Exact
    from ._symrs import RationalLike, SymbolLike, _SecondOrderKind
else:
    from ._symrs import (
        CartanReport,
        CharacteristicSet,
        DifferentialComponent,
        DifferentialRing,
        ExteriorDifferentialSystem,
        MoserReduction,
        PolarSpace,
        PolynomialForm,
        RosenfeldGroebner,
        ThomasDecomposition,
        characteristic_set,
        decompose,
        moser_reduce,
        rifsimp,
        rosenfeld_groebner,
        super_reduce,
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
    "MoserReduction",
    "NthOrderOdeSolution",
    "OdePowerSeriesSolution",
    "OdeSolution",
    "PointSymmetry",
    "PolarSpace",
    "PolynomialForm",
    "RosenfeldGroebner",
    "SecondOrderOdeSolution",
    "ThomasDecomposition",
    "characteristic_set",
    "decompose",
    "dsolve",
    "dsolve_system",
    "first_integral_from_symmetry",
    "first_order_point_symmetries",
    "kovacic",
    "lie_solve",
    "moser_reduce",
    "ode_series",
    "reduce_second_order_lie",
    "rifsimp",
    "rosenfeld_groebner",
    "second_order_point_symmetries",
    "super_reduce",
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


@overload
def dsolve(
    x: SymbolLike,
    a: RationalLike,
    b: _Exact,
    c: _Exact,
    *,
    constants: tuple[str, str] | None = None,
    kind: _SecondOrderKind = "constant",
    forcing: Iterable[Mapping[str, Any]] | None = None,
) -> SecondOrderOdeSolution: ...


@overload
def dsolve(
    x: SymbolLike,
    a: RationalLike,
    b: _Exact,
    c: _Exact,
    *,
    point: RationalLike,
    value: RationalLike,
    derivative: RationalLike,
    kind: _SecondOrderKind = "constant",
    forcing: Iterable[Mapping[str, Any]] | None = None,
) -> SecondOrderOdeSolution: ...


@overload
def dsolve(
    coeffs: Iterable[_Exact], forcing: _Exact, func: SymbolLike, var: SymbolLike,
) -> NthOrderOdeSolution: ...


def dsolve(*args: Any, **kwargs: Any) -> OdeSolution | SecondOrderOdeSolution | NthOrderOdeSolution:
    """Solve a supported linear ordinary differential equation.

    Pass an equation and an applied function, or use one of the coefficient forms:

    * ``dsolve(x, y, deriv_coeff, remainder, constant="C1", ic=None)`` solves
      ``deriv_coeff*y' + remainder = 0`` with a dependent symbol ``y``.
    * ``dsolve(x, a, b, c, ...)`` solves ``a*y'' + b*y' + c*y = forcing``
      for rational coefficients. With ``kind="cauchy_euler"``, multiply the
      first two terms by ``x**2`` and ``x``. Supply ``constants=("C1", "C2")``
      or give ``point``, ``value``, and ``derivative`` together for an IVP.
      ``forcing`` accepts a sequence of single-entry dictionaries, such as
      ``[{"polynomial": [1, 2]}]`` for ``1 + 2*x``.
    * ``dsolve(coeffs, forcing, func, var)`` takes constant rational coefficients
      in ascending derivative order and a forcing expression. It returns a
      particular solution and a homogeneous basis.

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
    >>> from symrs import S, diff, dsolve, exp, symbols
    >>> x, y = symbols("x", "y")
    >>> f = y(x)
    >>> solution = dsolve(diff(f, x) + f, f, constant="K")
    >>> solution.expr == S("K") * exp(-x)
    True
    >>> solution.verify()
    True
    """
    if "coeffs" in kwargs or "var" in kwargs or (
        args and isinstance(args[0], Iterable) and not isinstance(args[0], (Expr, str))
    ):
        return _solve_nth_order_ode(*args, **kwargs)
    if {"point", "value", "derivative"} & kwargs.keys():
        return _solve_second_order_ode_ivp(*args, **kwargs)
    if {"a", "b", "c", "kind", "forcing", "constants"} & kwargs.keys() or (
        len(args) == 4
        and (
            isinstance(args[1], (int, Fraction))
            or (isinstance(args[1], Expr) and args[1].as_rational() is not None)
        )
    ):
        return _solve_second_order_ode(*args, **kwargs)
    if {"eq", "func", "ics"} & kwargs.keys() or (
        len(args) == 2 and not ({"deriv_coeff", "remainder"} & kwargs.keys())
    ):
        return _solve_equation(*args, **kwargs)
    return _solve_first_order_ode(*args, **kwargs)


def _solve_equation(
    eq: ExprLike | Eq,
    func: Expr,
    *,
    ics: Mapping[Expr, ExprLike] | None = None,
    constant: str | None = None,
) -> OdeSolution | SecondOrderOdeSolution | NthOrderOdeSolution:
    residual = eq.as_expr() if isinstance(eq, Eq) else E(eq)
    data = None if ics is None else [(key, E(value)) for key, value in _initial_items(ics)]
    return _dsolve_equation(residual, func, ics=data, constant=constant)


def _initial_items(
    ics: Mapping[Expr, ExprLike], size: int | None = None
) -> list[tuple[Expr, ExprLike]]:
    if not isinstance(ics, Mapping):
        raise TypeError("ics must be a mapping from initial-condition expressions to values")
    if size is not None and len(ics) != size:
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


def _dependent_symbol(func: Expr, *parts: Expr) -> Expr:
    name = func.function_name()
    assert name is not None
    used = {value for part in (func, *parts) for value in part.free_symbols()}
    placeholder = symbol(name)
    while placeholder in used:
        name = f"_{name}"
        placeholder = symbol(name)
    return placeholder


def _exact_rational(expr: Expr) -> Fraction | None:
    value = expr.as_rational()
    return value if value is not None and expr == E(value) else None
