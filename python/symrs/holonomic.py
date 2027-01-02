"""Work with D-finite series, multivariate Ore operators, and q-hypergeometric sums.

The module provides polynomial recurrences, diagonals of multivariate series,
and certified coefficient asymptotics. Its q-hypergeometric tools compute
finite q-products and certify antidifferences and telescoping identities.
Ore algebras also support localized left Gröbner bases and formal telescoping.
"""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from typing import TYPE_CHECKING, Literal, overload

from . import _symrs
from .core import Expr

if TYPE_CHECKING:
    from ._domain_stubs import (
        CoefficientAsymptotic,
        HolonomicFunction,
        HolonomicLimits,
        IsolatedReal,
        MultivariateDiagonalCertificate,
        PRecursiveSequence,
        QGosperCertificate,
        QZeilbergerCertificate,
        _HolonomicModule,
    )
    from ._math_ext_stubs import OreAlgebra, OreGroebnerBasis, OrePolynomial, OreTelescoper

    _native: _HolonomicModule = _symrs._holonomic
else:
    _native = _symrs._holonomic
    CoefficientAsymptotic = _native.CoefficientAsymptotic
    HolonomicFunction = _native.HolonomicFunction
    HolonomicLimits = _native.HolonomicLimits
    IsolatedReal = _native.IsolatedReal
    MultivariateDiagonalCertificate = _native.MultivariateDiagonalCertificate
    PRecursiveSequence = _native.PRecursiveSequence
    QGosperCertificate = _native.QGosperCertificate
    QZeilbergerCertificate = _native.QZeilbergerCertificate
    OreAlgebra = _native.OreAlgebra
    OreGroebnerBasis = _native.OreGroebnerBasis
    OrePolynomial = _native.OrePolynomial
    OreTelescoper = _native.OreTelescoper

__all__ = [
    "CoefficientAsymptotic",
    "HolonomicFunction",
    "HolonomicLimits",
    "IsolatedReal",
    "MultivariateDiagonalCertificate",
    "OreAlgebra",
    "OreGroebnerBasis",
    "OrePolynomial",
    "OreTelescoper",
    "PRecursiveSequence",
    "QGosperCertificate",
    "QZeilbergerCertificate",
    "diagonal",
    "q_binomial",
    "q_factorial",
    "q_gosper",
    "q_pochhammer",
    "q_zeilberger",
    "rational_asymptotic",
    "square_root_asymptotic",
]


@overload
def diagonal(
    f: Expr | str | int | Fraction,
    x: Expr | str | Iterable[Expr | str] | None = None,
    y: Expr | str | None = None,
    *,
    variables: Iterable[Expr | str] | None = None,
    radicand: Expr | str | int | Fraction | None = None,
    certificate: Literal[False] = False,
    limits: HolonomicLimits | None = None,
) -> HolonomicFunction: ...


@overload
def diagonal(
    f: Expr | str | int | Fraction,
    x: Expr | str | Iterable[Expr | str] | None = None,
    y: Expr | str | None = None,
    *,
    variables: Iterable[Expr | str] | None = None,
    certificate: Literal[True],
    limits: HolonomicLimits | None = None,
) -> MultivariateDiagonalCertificate: ...


@overload
def diagonal(
    f: Expr | str | int | Fraction,
    x: Expr | str | Iterable[Expr | str] | None = None,
    y: Expr | str | None = None,
    *,
    variables: Iterable[Expr | str] | None = None,
    certificate: bool,
    limits: HolonomicLimits | None = None,
) -> HolonomicFunction | MultivariateDiagonalCertificate: ...


def diagonal(
    f: Expr | str | int | Fraction,
    x: Expr | str | Iterable[Expr | str] | None = None,
    y: Expr | str | None = None,
    *,
    variables: Iterable[Expr | str] | None = None,
    radicand: Expr | str | int | Fraction | None = None,
    certificate: bool = False,
    limits: HolonomicLimits | None = None,
) -> HolonomicFunction | MultivariateDiagonalCertificate:
    """Extract the equal-power coefficients of a series regular at the origin.

    Pass two symbols (default ``x``, ``y``) or an iterable of at least two
    distinct variables. The coefficient at index ``n`` uses exponent ``n``
    for every variable. For a rational function, ``certificate=True`` returns
    a Griffiths-Dwork identity and the series, using the last variable as the
    series parameter. Pass ``limits`` to bound differential order, degree or
    series work.

    With ``radicand=Q``, extract the bivariate diagonal of ``f * sqrt(Q)``.
    Both factors must be regular at the origin and ``Q(0, 0)`` must equal one.
    This branch has constant term one and does not support certificates.

    >>> from fractions import Fraction
    >>> from symrs.holonomic import diagonal
    >>> diagonal("1/(1 - x - y)").terms(5) == [1, 2, 6, 20, 70]
    True
    >>> diagonal(1, radicand="1 - x - y").terms(2) == [1, Fraction(-1, 4)]
    True
    """
    if x is not None and not isinstance(x, (Expr, str)):
        if variables is not None:
            raise TypeError("variables supplied twice")
        variables, x = x, None
    if variables is None:
        x = "x" if x is None else x
        y = "y" if y is None else y
        if not certificate:
            if radicand is not None:
                return _native._diagonal_square_root(f, radicand, x, y, limits=limits)
            return _native.diagonal(f, x, y, limits=limits)
        variables = (x, y)
    elif x is not None or y is not None:
        raise TypeError("pass either x and y or a variable iterable")
    if radicand is not None:
        raise TypeError("radicand requires a bivariate, non-certified diagonal")
    if certificate:
        return _native._diagonal_multivariate_certificate(f, variables, limits=limits)
    return _native._diagonal_multivariate(f, variables, limits=limits)


def rational_asymptotic(
    f: Expr | str | int | Fraction,
    variable: Expr | str = "x",
    *,
    limits: HolonomicLimits | None = None,
) -> CoefficientAsymptotic:
    """Find the leading coefficient asymptotic from a rational pole.

    The pole must be positive and strictly closer to the origin than any
    other pole. A pole of order ``m`` gives a factor ``n**(m - 1)``.

    Parameters
    ----------
    f : Expr, str, int, or Fraction
        Rational generating function regular at the origin.
    variable : Expr or str, optional
        Generating function symbol, defaulting to ``"x"``.

    Returns
    -------
    CoefficientAsymptotic
        Certified pole, exponent of ``n``, and exact algebraic amplitude.

    Examples
    --------
    The coefficients of ``1/(1 - 3*x)**2`` are ``(n + 1)*3**n``.

    >>> from symrs.holonomic import rational_asymptotic
    >>> result = rational_asymptotic("1/(1 - 3*x)^2")
    >>> result.exponent == 1 and not result.has_inverse_sqrt_pi
    True
    """
    return _native.rational_asymptotic(f, variable, limits=limits)


def square_root_asymptotic(
    a: Expr | str | int | Fraction,
    b: Expr | str | int | Fraction,
    c: Expr | str | int | Fraction,
    d: Expr | str | int | Fraction,
    variable: Expr | str = "x",
    *,
    limits: HolonomicLimits | None = None,
) -> CoefficientAsymptotic:
    """Find the leading coefficient asymptotic at a square-root singularity.

    The generating function is ``(a + b*sqrt(c))/d``. The branch has
    ``sqrt(c) = 1`` at the origin, where a removable singularity is allowed.
    The dominant singularity must be a simple positive zero of ``c`` with
    ``b`` nonzero there and no competing poles from ``d``.

    Parameters
    ----------
    a, b, c, d : Expr, str, int, or Fraction
        Univariate polynomials with rational coefficients.
    variable : Expr or str, optional
        Generating function symbol, defaulting to ``"x"``.

    Returns
    -------
    CoefficientAsymptotic
        Certified singularity, exponent ``-3/2``, and amplitude with a
        factor of ``1/sqrt(pi)``.

    Examples
    --------
    The Catalan generating function has leading growth
    ``4**n * n**(-3/2) / sqrt(pi)``.

    >>> from fractions import Fraction
    >>> from symrs.holonomic import square_root_asymptotic
    >>> result = square_root_asymptotic(1, -1, "1 - 4*x", "2*x")
    >>> result.exponent == Fraction(-3, 2) and result.has_inverse_sqrt_pi
    True
    """
    return _native.square_root_asymptotic(a, b, c, d, variable, limits=limits)


def q_pochhammer(a: Expr | str | int | Fraction, q: Expr | str, n: int) -> Expr:
    """Return the finite q-Pochhammer product ``(a; q)_n``.

    The product is ``prod(1 - a*q**j for j in range(n))``.

    Parameters
    ----------
    a : Expr, str, int, or Fraction
        A rational function of ``q`` with rational coefficients.
    q : Expr or str
        The symbol used as the base.
    n : int
        Nonnegative number of factors.

    Returns
    -------
    Expr
        The exact product; one for ``n = 0``.

    Examples
    --------
    >>> from symrs.holonomic import q_pochhammer
    >>> q_pochhammer("q", "q", 2).subs({"q": 2}).as_rational()
    Fraction(3, 1)
    """
    return _native.q_pochhammer(a, q, n)


def q_factorial(n: int, q: Expr | str = "q") -> Expr:
    """Return the q-factorial as a polynomial.

    Multiply the q-integers ``1 + q + ... + q**(j - 1)`` for
    ``j = 1, ..., n``. The polynomial can be evaluated at ``q = 1``.

    Parameters
    ----------
    n : int
        Nonnegative upper limit of the product.
    q : Expr or str, optional
        The base symbol, defaulting to ``"q"``.

    Returns
    -------
    Expr
        The exact polynomial; one for ``n = 0``.

    Examples
    --------
    >>> from symrs.holonomic import q_factorial
    >>> q_factorial(4).subs({"q": 1}).as_rational()
    Fraction(24, 1)
    """
    return _native.q_factorial(n, q)


def q_binomial(n: int, k: int, q: Expr | str = "q") -> Expr:
    """Return the Gaussian binomial coefficient as a polynomial.

    The Gaussian coefficient is the q-analogue of ``binom(n, k)``; evaluating
    it at ``q = 1`` recovers the ordinary binomial coefficient.

    Parameters
    ----------
    n, k : int
        Nonnegative upper and lower indices.
    q : Expr or str, optional
        The base symbol, defaulting to ``"q"``.

    Returns
    -------
    Expr
        The exact polynomial; zero when ``k > n``.

    Examples
    --------
    >>> from symrs.holonomic import q_binomial
    >>> q_binomial(5, 2).subs({"q": 1}).as_rational()
    Fraction(10, 1)
    """
    return _native.q_binomial(n, k, q)


def q_gosper(
    ratio: Expr | str | int | Fraction, q: Expr | str = "q", k: Expr | str = "K"
) -> QGosperCertificate | None:
    """Find a rational antidifference from a forward shift quotient.

    For a term ``T(k)`` and its quotient ``R(K) = T(k + 1)/T(k)``, find a
    multiplier ``M`` such that ``G(k) = M(K)*T(k)`` satisfies
    ``G(k + 1) - G(k) = T(k)``. Here ``K = q**k``.

    Parameters
    ----------
    ratio : Expr, str, int, or Fraction
        Forward shift quotient, rational in the symbols for ``q`` and ``K``.
    q, k : Expr or str, optional
        Distinct symbols for the base and ``K = q**k``, defaulting to
        ``"q"`` and ``"K"``. The shift replaces ``K`` by ``q*K``.

    Returns
    -------
    QGosperCertificate or None
        The verified multiplier, or ``None`` if no rational antidifference
        exists. Invalid input or an exhausted resource limit raises instead.

    Examples
    --------
    >>> from symrs.holonomic import q_gosper
    >>> certificate = q_gosper("q*(1 + K)")
    >>> certificate is not None and certificate.verify()
    True
    >>> q_gosper(1) is None
    True
    """
    return _native.q_gosper(ratio, q, k)


def q_zeilberger(
    n_ratio: Expr | str | int | Fraction,
    k_ratio: Expr | str | int | Fraction,
    q: Expr | str = "q",
    n: Expr | str = "N",
    k: Expr | str = "K",
) -> QZeilbergerCertificate:
    """Find a telescoping identity from two forward shift quotients.

    The algorithm finds a linear combination of forward shifts in ``n`` of
    a summand ``F(n, k)`` that equals a forward difference in ``k``.
    Summing the identity can leave nonzero boundary terms.

    Parameters
    ----------
    n_ratio, k_ratio : Expr, str, int, or Fraction
        The quotients ``F(n + 1, k)/F(n, k)`` and
        ``F(n, k + 1)/F(n, k)``. They must be compatible rational
        functions of the three symbols for ``q``, ``N``, and ``K``.
    q, n, k : Expr or str, optional
        Distinct symbols for the base, ``N = q**n``, and ``K = q**k``,
        defaulting to ``"q"``, ``"N"``, and ``"K"``.

    Returns
    -------
    QZeilbergerCertificate
        Verified coefficients of the forward shifts and a multiplier for
        the discrete flux. Failure to find a certificate raises an exception.

    Examples
    --------
    A summand independent of ``n`` with a rational antidifference in ``k``
    admits a telescoper of order zero.

    >>> from symrs.holonomic import q_zeilberger
    >>> certificate = q_zeilberger(1, "q*(1 + K)")
    >>> certificate.verify(), len(certificate.coefficients)
    (True, 1)
    """
    return _native.q_zeilberger(n_ratio, k_ratio, q, n, k)
