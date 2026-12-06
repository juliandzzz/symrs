"""Exact calculus, integral transforms, series, and summation."""

from __future__ import annotations

from operator import index
from typing import TYPE_CHECKING, Literal, SupportsIndex, overload

from ._symrs import (
    AsymptoticSeries,
    BarycentricInterpolator,
    BSpline,
    ChebyshevSeries,
    Contour,
    CreativeTelescopingCertificate,
    FourierSeries,
    GevreyTransseries,
    GosperCertificate,
    IntegralExpansion,
    Mobius,
    PadeApproximant,
    RemezApproximation,
    RuleIntegrateResult,
    StepOverview,
    WkbExpansion,
    _directional_limit,
    _series_at_positive_infinity,
    batch_integrate,
    batch_integrate_rubi_ir,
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
    integrate_rubi_ir,
    integrate_rules,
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
    residue,
    residue_at_infinity,
    rubi_ir_rule_count,
    schwarz_christoffel_integrand,
    slow_manifold_expansion,
    sokhotski_plemelj,
    stationary_phase,
    stirling_coefficients,
    summation,
    wkb_expansion,
)
from ._symrs import (
    definite_integrate as _definite_integrate,
)
from .core import E, Expr, ExprLike, _Infinity

if TYPE_CHECKING:
    from ._math_ext_stubs import (
        NonElementaryCertificate,
        RischResult,
        integrate_risch,
    )
    from ._symrs import LimitTarget as _NativeLimitTarget
    from ._symrs import RationalLike, SymbolLike, VerificationMode

    LimitTarget = _NativeLimitTarget | _Infinity
    IntegrationBound = RationalLike | Expr | _Infinity
else:
    from ._symrs import (
        NonElementaryCertificate,
        RischResult,
        integrate_risch,
    )

__all__ = [
    "AsymptoticSeries",
    "BSpline",
    "BarycentricInterpolator",
    "ChebyshevSeries",
    "Contour",
    "CreativeTelescopingCertificate",
    "FourierSeries",
    "GevreyTransseries",
    "GosperCertificate",
    "IntegralExpansion",
    "Mobius",
    "NonElementaryCertificate",
    "PadeApproximant",
    "RemezApproximation",
    "RischResult",
    "RuleIntegrateResult",
    "StepOverview",
    "WkbExpansion",
    "batch_integrate",
    "batch_integrate_rubi_ir",
    "borel_pade",
    "borel_ray_poles",
    "borel_transform",
    "bspline_basis",
    "chebyshev_interpolant",
    "creative_telescoping_geometric",
    "definite_integrate",
    "diff",
    "dirac_delta",
    "distributional_derivative",
    "dominant_balances",
    "fourier_transform",
    "gosper_sum",
    "heaviside",
    "hilbert_transform",
    "integrate",
    "integrate_risch",
    "integrate_rubi_ir",
    "integrate_rules",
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
    "principal_value_reciprocal",
    "remez_minimax",
    "residue",
    "residue_at_infinity",
    "rubi_ir_rule_count",
    "schwarz_christoffel_integrand",
    "series",
    "slow_manifold_expansion",
    "sokhotski_plemelj",
    "stationary_phase",
    "stirling_coefficients",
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
        return E(expr).derivative(var, count)
    if not rest:
        return E(expr).derivative(var, 1)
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
    *,
    verify: None = None,
    trace: Literal[False] = False,
) -> Expr:
    """Find an antiderivative or integrate over an interval specified as a tuple."""
    ...


@overload
def integrate(
    expr: ExprLike,
    var: SymbolLike,
    lower: IntegrationBound,
    upper: IntegrationBound,
    *,
    verify: None = None,
    trace: Literal[False] = False,
) -> Expr:
    """Integrate over an interval specified by separate lower and upper bounds."""
    ...


@overload
def integrate(
    expr: ExprLike,
    var: SymbolLike,
    lower: None = None,
    upper: None = None,
    *,
    verify: VerificationMode,
    trace: bool = False,
) -> RuleIntegrateResult:
    """Return the indefinite rule integration result using the specified verification mode."""
    ...


@overload
def integrate(
    expr: ExprLike,
    var: SymbolLike,
    lower: None = None,
    upper: None = None,
    *,
    verify: VerificationMode | None = None,
    trace: Literal[True],
) -> RuleIntegrateResult:
    """Return the indefinite rule integration result with a trace of the applied rules."""
    ...


@overload
def integrate(
    expr: ExprLike,
    var: SymbolLike,
    lower: None = None,
    upper: None = None,
    *,
    verify: VerificationMode | None = None,
    trace: bool = False,
) -> Expr | RuleIntegrateResult:
    """Find an antiderivative or return the rule outcome if verification or tracing selects it."""
    ...


def integrate(
    expr: ExprLike,
    var: SymbolLike | tuple[SymbolLike, IntegrationBound, IntegrationBound],
    lower: IntegrationBound | None = None,
    upper: IntegrationBound | None = None,
    *,
    verify: VerificationMode | None = None,
    trace: bool = False,
) -> Expr | RuleIntegrateResult:
    """Find an antiderivative or compute an exact definite integral.

    Parameters
    ----------
    expr : ExprLike
        Integrand.
    var : SymbolLike or tuple of (SymbolLike, IntegrationBound, IntegrationBound)
        Integration variable or a tuple ``(symbol, lower, upper)``.
    lower, upper : IntegrationBound, optional
        Bounds for a definite integral; provide both only when ``var`` is a
        single symbol. See `definite_integrate` for the supported bounds.
    verify : {"none", "symbolic", "numeric", "both"}, optional
        Indefinite integration only. Select the rule integrator and request the
        specified derivative checks, or disable checking with ``"none"``.
    trace : bool, default=False
        Indefinite integration only. Record the rules applied.

    Returns
    -------
    Expr or RuleIntegrateResult
        A local antiderivative without a constant of integration, or the exact
        definite integral. Passing ``verify`` other than ``None`` or setting
        ``trace=True`` returns the rule outcome and any requested diagnostics
        instead; inspect ``solved`` before using its expression.

    Examples
    --------
    >>> from fractions import Fraction
    >>> from symrs import integrate, symbols
    >>> x = symbols("x")
    >>> integrate("x^2", x) == x**3 / 3
    True
    >>> integrate("x^2", (x, 0, 1)) == Fraction(1, 3)
    True
    >>> result = integrate("x^2", x, verify="symbolic", trace=True)
    >>> result.solved and result.verified and result.expr == x**3 / 3
    True
    """
    if isinstance(var, tuple):
        if lower is not None or upper is not None:
            raise TypeError("pass bounds in the interval tuple or as separate arguments, not both")
        var, lower, upper = var
    elif lower is None and upper is None:
        coerced = E(expr)
        if verify is not None or trace:
            return integrate_rules(coerced, var, verify=verify, trace=trace)
        try:
            return coerced.integrate(var)
        except ValueError:
            rule_result = integrate_rules(coerced, var)
            if rule_result.solved and rule_result.expr is not None:
                return rule_result.expr
            raise
    if lower is None or upper is None:
        raise TypeError("definite integration requires both lower and upper bounds")
    if verify is not None or trace:
        raise TypeError("verify and trace are only available for indefinite integration")
    return definite_integrate(expr, var, lower, upper)


def definite_integrate(
    expr: ExprLike, var: SymbolLike, lower: IntegrationBound, upper: IntegrationBound
) -> Expr:
    """Integrate exactly over supported real bounds.

    Parameters
    ----------
    expr : ExprLike
        Integrand in one variable.
    var : SymbolLike
        Integration variable, given as a symbol or its name.
    lower, upper : IntegrationBound
        Exact real endpoints independent of the integration variable, or
        signed infinities ``-oo`` and ``oo``. Symbolic finite bounds may
        carry domain conditions, which are retained in the result. Unordered
        symbolic endpoints use the oriented integral after domain checking;
        provably non-increasing bounds are rejected. Rational multiples of pi
        are supported for trigonometric-polynomial integrands.

    Returns
    -------
    Expr
        The certified value of the definite integral.

    Raises
    ------
    ValueError
        If the interval is invalid, the integrand has other variables, or
        the integral diverges.
    NotImplementedError
        If the interval domain, antiderivative, or an endpoint limit cannot
        be established.

    Examples
    --------
    >>> from symrs import cos, definite_integrate, pi, symbols
    >>> x = symbols("x")
    >>> definite_integrate(cos(x), x, 0, pi / 2) == 1
    True
    """
    lower_bound = ("-oo" if lower.negative else "oo") if isinstance(lower, _Infinity) else lower
    upper_bound = ("-oo" if upper.negative else "oo") if isinstance(upper, _Infinity) else upper
    return _definite_integrate(E(expr), var, lower_bound, upper_bound)


def limit(
    expr: ExprLike,
    var: SymbolLike,
    target: LimitTarget,
    *,
    direction: Literal["both", "+", "-"] = "both",
) -> Expr | float:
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
    Expr or float
        A finite symbolic value or a signed floating-point infinity.

    Examples
    --------
    >>> from symrs import limit, oo
    >>> limit("sin(x)/x", "x", 0) == 1
    True
    >>> limit("x*log(x)", "x", 0, direction="+") == 0
    True
    >>> limit("x^2", "x", oo) == float("inf")
    True
    """
    if isinstance(target, _Infinity):
        target = "-oo" if target.negative else "oo"
    return _directional_limit(E(expr), var, target, direction)


def series(
    expr: ExprLike, var: SymbolLike, point: RationalLike | _Infinity = 0, order: int = 6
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
    >>> from symrs import series, symbols
    >>> x = symbols("x")
    >>> series("x^3", x, point=1, order=1) == 1 + 3 * (x - 1)
    True
    """
    if isinstance(point, _Infinity):
        if point.negative:
            raise ValueError("series at negative infinity is not supported")
        return _series_at_positive_infinity(E(expr), var, order)
    return E(expr).series(var, point, order)
