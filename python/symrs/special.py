"""Construct symbolic special functions or evaluate supported real functions numerically.

The elementary functions accept inputs convertible by `symrs.E`; most other
symbolic constructors take exact expressions, integers, or rational numbers.
For binary64 results rather than symbolic expressions, use `eval_special`
for a single point or `eval_special_batch` for a sequence in input order.

Examples
--------
>>> from symrs import E
>>> from symrs.special import asin, eval_special_batch, gamma, legendre_p, sin
>>> sin("x") == E("sin(x)")
True
>>> str(asin("x"))
'ArcSin(x)'
>>> gamma(5) == E(24)
True
>>> legendre_p(2, 1) == E(1)
True
>>> [round(value, 6) for value in eval_special_batch("erf", [-1.0, 0.0, 1.0])]
[-0.842701, 0.0, 0.842701]
"""

from __future__ import annotations

from collections.abc import Callable

from ._symrs import (
    acot,
    acoth,
    acsc,
    acsch,
    appell_f1,
    asec,
    asech,
    associated_laguerre,
    atanh,
    besseli,
    besselj,
    besselk,
    bessely,
    chebyshev_t,
    chebyshev_u,
    cos_integral,
    cosh_integral,
    digamma,
    elliptic_e,
    elliptic_f,
    elliptic_k,
    elliptic_pi,
    erf,
    erfc,
    eval_special,
    eval_special_batch,
    exp_integral_e,
    exp_integral_ei,
    fresnel_c,
    fresnel_s,
    gamma,
    gegenbauer_c,
    hermite_h,
    hermite_he,
    hurwitz_zeta,
    hyper,
    jacobi_p,
    laguerre_l,
    legendre_p,
    log_gamma,
    log_integral,
    polygamma,
    polylog,
    product_log,
    sin_integral,
    sinh_integral,
    upper_gamma,
    wigner_d,
    zeta,
)
from .core import E, Expr, ExprLike, func, pow_rational

__all__ = [
    "acos",
    "acot",
    "acoth",
    "acsc",
    "acsch",
    "appell_f1",
    "asec",
    "asech",
    "asin",
    "associated_laguerre",
    "atan",
    "atanh",
    "besseli",
    "besselj",
    "besselk",
    "bessely",
    "chebyshev_t",
    "chebyshev_u",
    "cos",
    "cos_integral",
    "cosh",
    "cosh_integral",
    "digamma",
    "elliptic_e",
    "elliptic_f",
    "elliptic_k",
    "elliptic_pi",
    "erf",
    "erfc",
    "eval_special",
    "eval_special_batch",
    "exp",
    "exp_integral_e",
    "exp_integral_ei",
    "fresnel_c",
    "fresnel_s",
    "gamma",
    "gegenbauer_c",
    "hermite_h",
    "hermite_he",
    "hurwitz_zeta",
    "hyper",
    "jacobi_p",
    "laguerre_l",
    "legendre_p",
    "log",
    "log_gamma",
    "log_integral",
    "polygamma",
    "polylog",
    "product_log",
    "sin",
    "sin_integral",
    "sinh",
    "sinh_integral",
    "sqrt",
    "tan",
    "tanh",
    "upper_gamma",
    "wigner_d",
    "zeta",
]


def _unary(head: str) -> Callable[[ExprLike], Expr]:
    def apply(value: ExprLike) -> Expr:
        return func(head, E(value))

    apply.__name__ = head
    apply.__doc__ = """Construct the symbolic function ``{head}`` at an exact argument.

    Parameters
    ----------
    value : ExprLike
        Argument convertible to an exact expression by `symrs.E`.

    Returns
    -------
    Expr
        The exact function value or a symbolic application.

    Examples
    --------
    >>> from symrs.special import {name}
    >>> str({name}("x"))
    '{head}(x)'
    """.format(head=head, name=head.replace("Arc", "a").lower())
    return apply


sin = _unary("sin")
cos = _unary("cos")
tan = _unary("tan")
exp = _unary("exp")
log = _unary("log")
atan = _unary("ArcTan")
asin = _unary("ArcSin")
acos = _unary("ArcCos")
sinh = _unary("sinh")
cosh = _unary("cosh")
tanh = _unary("tanh")


def sqrt(value: ExprLike) -> Expr:
    """Return the principal square root as an exact expression.

    Parameters
    ----------
    value : ExprLike
        Radicand convertible to an exact expression by `symrs.E`.

    Returns
    -------
    Expr
        The exact square root, represented symbolically when necessary.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.special import sqrt
    >>> sqrt(9) == E(3)
    True
    >>> sqrt("x") == E("x^(1/2)")
    True
    """
    return pow_rational(E(value), 1, 2)
