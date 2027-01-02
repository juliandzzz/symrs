"""Exact calculus, integral transforms, series, and summation."""

from __future__ import annotations

from operator import index
from typing import TYPE_CHECKING, Literal, SupportsIndex, overload

from ._symrs import (
    AsymptoticSeries,
    BarycentricInterpolator,
    BSpline,
    ChebyshevSeries,
    ComplexLimitResult,
    Contour,
    CreativeTelescopingCertificate,
    FourierSeries,
    GevreyTransseries,
    GosperCertificate,
    IntegralExpansion,
    LimitResult,
    Mobius,
    NonElementaryCertificate,
    PadeApproximant,
    PiecewiseLimitResult,
    RemezApproximation,
    RischResult,
    StepOverview,
    WkbExpansion,
    _complex_limit,
    _definite_integrate,
    _directional_limit,
    _piecewise_limit,
    _residue,
    _series_at_positive_infinity,
    batch_integrate,
    borel_pade,
    borel_ray_poles,
    borel_transform,
    bspline_basis,
    chebyshev_interpolant,
    creative_telescoping_geometric,
    dirac_delta,
    distributional_derivative,
    dominant_balances,
    fourier_transform,
    gosper_sum,
    heaviside,
    hilbert_transform,
    integrate_by_parts,
    inverse_fourier_transform,
    inverse_laplace_transform,
    inverse_mellin_transform,
    joukowski,
    laplace_interior,
    laplace_transform,
    mellin_transform,
    multivariate_taylor,
    pade_approximant,
    piecewise_jump_derivative,
    principal_value_reciprocal,
    remez_minimax,
    risch,
    schwarz_christoffel_integrand,
    slow_manifold_expansion,
    sokhotski_plemelj,
    stationary_phase,
    stirling_coefficients,
    substitute_integral,
    summation,
    wkb_expansion,
)
from .core import E, Expr, ExprLike, _Infinity

if TYPE_CHECKING:
    from ._symrs import LimitTarget as _NativeLimitTarget
    from ._symrs import RationalLike, SymbolLike

    LimitTarget = _NativeLimitTarget | _Infinity
    IntegrationBound = RationalLike | Expr | _Infinity

__all__ = [
    "AsymptoticSeries",
    "BSpline",
    "BarycentricInterpolator",
    "ChebyshevSeries",
    "ComplexLimitResult",
    "Contour",
    "CreativeTelescopingCertificate",
    "FourierSeries",
    "GevreyTransseries",
    "GosperCertificate",
    "IntegralExpansion",
    "LimitResult",
    "Mobius",
    "NonElementaryCertificate",
    "PadeApproximant",
    "PiecewiseLimitResult",
    "RemezApproximation",
    "RischResult",
    "StepOverview",
    "WkbExpansion",
    "batch_integrate",
    "borel_pade",
    "borel_ray_poles",
    "borel_transform",
    "bspline_basis",
    "chebyshev_interpolant",
    "complex_limit",
    "creative_telescoping_geometric",
    "diff",
    "dirac_delta",
    "distributional_derivative",
    "dominant_balances",
    "fourier_transform",
    "gosper_sum",
    "heaviside",
    "hilbert_transform",
    "integrate",
    "integrate_by_parts",
    "inverse_fourier_transform",
    "inverse_laplace_transform",
    "inverse_mellin_transform",
    "joukowski",
    "laplace_interior",
    "laplace_transform",
    "limit",
    "mellin_transform",
    "multivariate_taylor",
    "pade_approximant",
    "piecewise_jump_derivative",
    "piecewise_limit",
    "principal_value_reciprocal",
    "remez_minimax",
    "residue",
    "risch",
    "schwarz_christoffel_integrand",
    "series",
    "slow_manifold_expansion",
    "sokhotski_plemelj",
    "stationary_phase",
    "stirling_coefficients",
    "substitute_integral",
    "summation",
    "wkb_expansion",
]


def diff(
    expr: ExprLike,
    var: SymbolLike,
    *rest: SymbolLike | SupportsIndex,
    order: SupportsIndex | None = None,
) -> Expr:
    """Differentiate a symbolic expression with respect to one or more symbols.

    Parameters
    ----------
    expr : ExprLike
        Expression to differentiate.
    var : SymbolLike
        First differentiation variable, given as a symbol or its name.
    *rest : SymbolLike or SupportsIndex
        Additional variables and optional derivative orders, following
        ``diff(f, x, 2)``, ``diff(f, x, y)``, or ``diff(f, x, 2, y, 1)``.
    order : SupportsIndex, optional
        Derivative order when differentiating with respect to a single variable.

    Returns
    -------
    Expr
        The requested partial or higher-order derivative.

    Examples
    --------
    >>> from symrs import diff, symbols
    >>> x, y = symbols("x y")
    >>> diff("x^3 + x", x, order=2) == 6 * x
    True
    >>> diff(x**2 * y**3, x, y) == 6 * x * y**2
    True
    """
    if order is not None:
        if rest:
            raise TypeError("order keyword cannot be combined with multiple positional arguments")
        count = index(order)
        if count < 1:
            raise ValueError("derivative order must be at least one")
        return E(expr).diff(var, order=count)
    normalized: list[SymbolLike | int] = [var]
    for item in rest:
        if isinstance(item, SupportsIndex) and not isinstance(item, bool):
            normalized.append(index(item))
        else:
            normalized.append(item)
    return E(expr).diff(*normalized)


@overload
def integrate(
    expr: ExprLike,
    var: SymbolLike | tuple[SymbolLike, IntegrationBound, IntegrationBound],
    lower: None = None,
    upper: None = None,
) -> Expr:
    """Find an antiderivative or integrate over an interval specified as a tuple."""
    ...


@overload
def integrate(
    expr: ExprLike,
    var: SymbolLike,
    lower: IntegrationBound,
    upper: IntegrationBound,
) -> Expr:
    """Integrate over an interval specified by separate lower and upper bounds."""
    ...


def integrate(
    expr: ExprLike,
    var: SymbolLike | tuple[SymbolLike, IntegrationBound, IntegrationBound],
    lower: IntegrationBound | None = None,
    upper: IntegrationBound | None = None,
) -> Expr:
    """Find an antiderivative or compute an exact definite integral.

    Use `risch` for elementary decisions and certificates, `risch` with
    ``special=True`` to also try special functions, or `Expr.integrate_with_steps`
    for a derivation.

    Parameters
    ----------
    expr : ExprLike
        Integrand.
    var : SymbolLike or tuple of (SymbolLike, IntegrationBound, IntegrationBound)
        Integration variable or a tuple ``(symbol, lower, upper)``.
    lower, upper : IntegrationBound, optional
        Exact real endpoints independent of the integration variable, or signed
        infinities ``-oo`` and ``oo``. Pass both bounds here or in the tuple.
        Symbolic bounds retain their domain conditions. Unordered symbolic
        endpoints use the oriented integral after domain checking. Rational
        multiples of pi are supported for trigonometric polynomials.

    Returns
    -------
    Expr
        A local antiderivative without a constant of integration, or the exact
        definite integral.

    Raises
    ------
    ValueError
        If the interval is provably non-increasing or the integral diverges.
    NotImplementedError
        If the domain, primitive, or an endpoint limit cannot be established.

    Examples
    --------
    >>> from fractions import Fraction
    >>> from symrs import S, integrate
    >>> x = S("x")
    >>> integrate("x^2", x) == x**3 / 3
    True
    >>> integrate("x^2", (x, 0, 1)) == Fraction(1, 3)
    True
    """
    if isinstance(var, tuple):
        if lower is not None or upper is not None:
            raise TypeError("pass bounds in the interval tuple or as separate arguments, not both")
        var, lower, upper = var
    elif lower is None and upper is None:
        return E(expr).integrate(var)
    if lower is None or upper is None:
        raise TypeError("definite integration requires both lower and upper bounds")
    lower_bound = ("-oo" if lower.negative else "oo") if isinstance(lower, _Infinity) else lower
    upper_bound = ("-oo" if upper.negative else "oo") if isinstance(upper, _Infinity) else upper
    return _definite_integrate(E(expr), var, lower_bound, upper_bound)


def limit(
    expr: ExprLike,
    var: SymbolLike,
    target: LimitTarget,
    *,
    direction: Literal["both", "+", "-"] = "both",
) -> LimitResult:
    """Compute a real limit at a finite point or at positive or negative infinity.

    Parameters
    ----------
    expr : ExprLike
        Expression whose limit to find.
    var : SymbolLike
        Variable that approaches the target, given as a symbol or its name.
    target : LimitTarget
        Exact finite point independent of the variable (two-sided), a float,
        or an infinity such as ``oo``, ``-oo`` or the strings ``"oo"`` and
        ``"-oo"``. A finite float is treated as its exact binary rational value.
    direction : {"both", "+", "-"}, default="both"
        At a finite point, approach from both sides, from the right, or from the left.

    Returns
    -------
    LimitResult
        A strongly typed limit outcome (finite exact expression or signed infinity).
        Use ``.value`` to extract the finite ``Expr`` (raising ``ValueError`` if
        infinite), ``.expr`` for ``Expr | None``, or ``.is_finite`` /
        ``.is_positive_infinity`` / ``.is_negative_infinity`` to inspect the kind.

    Examples
    --------
    >>> from symrs import limit, oo
    >>> limit("sin(x)/x", "x", 0).value == 1
    True
    >>> limit("x*log(x)", "x", 0, direction="+").value == 0
    True
    >>> limit("x^2", "x", oo).is_positive_infinity
    True
    """
    if isinstance(target, _Infinity):
        target = "-oo" if target.negative else "oo"
    return _directional_limit(E(expr), var, target, direction)


def piecewise_limit(
    expr: ExprLike,
    var: SymbolLike,
    target: LimitTarget,
    direction: Literal["both", "+", "-"] = "both",
) -> PiecewiseLimitResult:
    """Opt-in conditional real limit retaining unresolved parameter sign splits."""
    if isinstance(target, _Infinity):
        target = "-oo" if target.negative else "oo"
    return _piecewise_limit(E(expr), var, target, direction)


def complex_limit(
    expr: ExprLike,
    var: SymbolLike,
    point: ExprLike | tuple[RationalLike, RationalLike] | float | _Infinity,
    *,
    direction: ExprLike | tuple[RationalLike, RationalLike] | None = None,
    angle: ExprLike | None = None,
) -> ComplexLimitResult:
    """Opt-in directional complex limit along a Gaussian rational ray or real angle."""
    if isinstance(point, _Infinity):
        if point.negative:
            raise ValueError("use oo for the Riemann point at infinity")
        resolved_point: Expr | tuple[RationalLike, RationalLike] | float | str = "oo"
    elif isinstance(point, (tuple, float, str)):
        resolved_point = point
    else:
        resolved_point = E(point)
    resolved_dir: Expr | tuple[RationalLike, RationalLike] | None = (
        None
        if direction is None
        else (direction if isinstance(direction, tuple) else E(direction))
    )
    resolved_angle = None if angle is None else E(angle)
    return _complex_limit(E(expr), var, resolved_point, resolved_dir, resolved_angle)


def residue(expr: ExprLike, var: SymbolLike, point: ExprLike | float | _Infinity) -> Expr:
    """Return the residue of ``expr`` times ``d(var)`` at a point or infinity.

    At a finite exact point, extract the coefficient of ``(var - point)**-1``.
    At ``oo`` (also ``"oo"`` or ``float("inf")``), return the negative of the
    coefficient of ``var**-1`` in the expansion at infinity.

    Examples
    --------
    >>> from symrs import S, oo, residue
    >>> x = S("x")
    >>> residue(1 / (x - 2), x, 2) == 1
    True
    >>> residue(1 / x, x, oo) == -1
    True
    """
    if isinstance(point, _Infinity):
        if point.negative:
            raise ValueError("use oo for the residue at infinity")
        center = None
    elif isinstance(point, float):
        if point != float("inf"):
            raise TypeError("residue requires an exact point or positive infinity")
        center = None
    elif isinstance(point, str) and point == "oo":
        center = None
    else:
        center = E(point)
    return _residue(E(expr), var, center)


def series(
    expr: ExprLike, var: SymbolLike, point: ExprLike | _Infinity = 0, order: int = 6
) -> Expr:
    """Expand an expression about an exact point.

    At finite points this accepts Taylor expansions and supported Laurent or
    Puiseux germs; a supported real branch is preserved. An unsupported pole
    or branch singularity raises rather than producing undefined coefficients.

    Parameters
    ----------
    expr : ExprLike
        Expression to expand.
    var : SymbolLike
        Series variable, given as a symbol or its name.
    point : RationalLike or _Infinity, default=0
        Rational center or ``oo`` for an asymptotic expansion at positive infinity.
    order : int, default=6
        Highest degree to retain, inclusive; must be nonnegative.

    Returns
    -------
    Expr
        The truncated expansion in ``var - point``, or in inverse powers of
        ``var`` at infinity, without a remainder term.

    Examples
    --------
    >>> from symrs import S, series
    >>> x = S("x")
    >>> series("x^3", x, point=1, order=1) == 1 + 3 * (x - 1)
    True
    """
    if isinstance(point, _Infinity):
        if point.negative:
            raise ValueError("series at negative infinity is not supported")
        return _series_at_positive_infinity(E(expr), var, order)
    return E(expr).series(var, E(point), order)
