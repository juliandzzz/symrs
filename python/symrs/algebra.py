"""Symbolic algebra, matrix operations, and vector calculus."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._symrs import (
    AlgebraicExtension,
    AlgebraicRoot,
    BraidedFusionCategory,
    CharacterTable,
    CoordSystem,
    CycleIndex,
    Egf,
    EnvelopingAlgebra,
    FiniteGroup,
    FiniteRelation,
    FormalContext,
    FusionRing,
    GaloisConnection,
    Grassmann,
    HeytingAlgebra,
    HopfAlgebra,
    Lattice,
    LieSuperalgebra,
    Matrix,
    ModularData,
    Ogf,
    Permutation,
    PlaneCurve,
    PlaneSingularity,
    Polynomial,
    Poset,
    ProjectiveIntersection,
    PuiseuxBranch,
    RationalPolynomial,
    SingularityTransfer,
    SpeciesCycleIndex,
    SuperMatrix,
    UqSl2,
    curl,
    divergence,
    factor_with_extensions,
    gradient,
    groebner,
    hermite_normal_form,
    hessian,
    jacobian,
    jordan_normal_form,
    laplacian,
    polynomial,
    projective_curve_intersection,
    projective_plane_genus,
    q_clebsch_gordan,
    q_number,
    q_serre_relations,
    quantum_r_matrix,
    rational_canonical_form,
    singularity_transfer,
    smith_normal_form,
    verify_quantum_yang_baxter,
    wronskian,
)
from .core import E, Expr, ExprLike

if TYPE_CHECKING:
    from ._symrs import ExtensionLike, SymbolLike

__all__ = [
    "AlgebraicExtension",
    "AlgebraicRoot",
    "BraidedFusionCategory",
    "CharacterTable",
    "CoordSystem",
    "CycleIndex",
    "Egf",
    "EnvelopingAlgebra",
    "FiniteGroup",
    "FiniteRelation",
    "FormalContext",
    "FusionRing",
    "GaloisConnection",
    "Grassmann",
    "HeytingAlgebra",
    "HopfAlgebra",
    "Lattice",
    "LieSuperalgebra",
    "M",
    "Matrix",
    "ModularData",
    "Ogf",
    "Permutation",
    "PlaneCurve",
    "PlaneSingularity",
    "Polynomial",
    "Poset",
    "ProjectiveIntersection",
    "PuiseuxBranch",
    "RationalPolynomial",
    "SingularityTransfer",
    "SpeciesCycleIndex",
    "SuperMatrix",
    "UqSl2",
    "apart",
    "cancel",
    "coeff",
    "collect",
    "curl",
    "denom",
    "divergence",
    "expand",
    "factor",
    "factor_with_extensions",
    "fraction",
    "gcd",
    "gradient",
    "groebner",
    "hermite_normal_form",
    "hessian",
    "jacobian",
    "jordan_normal_form",
    "laplacian",
    "numer",
    "polynomial",
    "projective_curve_intersection",
    "projective_plane_genus",
    "q_clebsch_gordan",
    "q_number",
    "q_serre_relations",
    "quantum_r_matrix",
    "rational_canonical_form",
    "singularity_transfer",
    "smith_normal_form",
    "together",
    "verify_quantum_yang_baxter",
    "wronskian",
]

M = Matrix


def expand(expr: ExprLike) -> Expr:
    """Expand products and nonnegative integer powers in a symbolic expression.

    Parameters
    ----------
    expr : ExprLike
        Expression to expand.

    Returns
    -------
    Expr
        The expanded expression.

    Examples
    --------
    >>> from symrs import expand, symbols
    >>> x = symbols("x")
    >>> expand("(x + 1)^2") == x**2 + 2*x + 1
    True
    """
    return E(expr).expand()


def factor(
    expr: ExprLike, var: SymbolLike | None = None, extension: ExtensionLike | None = None
) -> Expr:
    """Factor a polynomial over the rationals or the supplied algebraic extensions.

    Parameters
    ----------
    expr : ExprLike
        Polynomial to factor.
    var : SymbolLike, optional
        If given, require the polynomial to be in this variable alone.
    extension : ExtensionLike, optional
        An algebraic extension, root, algebraic expression, or iterable of
        these. Omit to factor over the rationals.

    Returns
    -------
    Expr
        The polynomial as a product of factors over the selected field.

    Examples
    --------
    >>> from symrs import factor, symbols
    >>> x = symbols("x")
    >>> factor("x^2 - 1") == (x - 1)*(x + 1)
    True
    """
    return E(expr).factor(var, extension)


def collect(expr: ExprLike, var: SymbolLike) -> Expr:
    """Group additive terms by their explicit nonnegative integer powers of a symbol.

    Parameters
    ----------
    expr : ExprLike
        Expression whose terms to group; products are not expanded first.
    var : SymbolLike
        Symbol to collect powers of, given as an expression or a name.

    Returns
    -------
    Expr
        Sum with the coefficient of each collected power grouped together.

    Examples
    --------
    >>> from symrs import collect, symbols
    >>> x, y = symbols("x", "y")
    >>> collect("x*y + x + 1", x) == x*(y + 1) + 1
    True
    """
    return E(expr).collect(var)


def together(expr: ExprLike, *, conditions: bool = True) -> Expr:
    """Combine rational terms over a single denominator.

    Parameters
    ----------
    expr : ExprLike
        Expression to combine.
    conditions : bool, default=True
        Keep domain guards when True; strip them for unchecked rational algebra when False.

    Returns
    -------
    Expr
        A combined fraction or its simplified form.

    Examples
    --------
    >>> from symrs import symbols, together
    >>> x, y = symbols("x", "y")
    >>> together("1/x + 1/y") == (x + y)/(x*y)
    True
    """
    return E(expr).together(conditions=conditions)


def cancel(expr: ExprLike, *, conditions: bool = True) -> Expr:
    """Cancel common polynomial factors of the numerator and denominator.

    Parameters
    ----------
    expr : ExprLike
        Rational expression to reduce.
    conditions : bool, default=True
        Keep domain guards when True; strip them for unchecked rational algebra when False.

    Returns
    -------
    Expr
        Reduced expression, which can be defined at points excluded by the
        original denominator.

    Examples
    --------
    >>> from symrs import cancel, symbols
    >>> x = symbols("x")
    >>> cancel("(x^2 - 1)/(x - 1)") == x + 1
    True
    """
    return E(expr).cancel(conditions=conditions)


def coeff(expr: ExprLike, var: SymbolLike, power: int = 1) -> Expr:
    """Extract the exact polynomial coefficient of ``var**power``.

    Parameters
    ----------
    expr : ExprLike
        Expression polynomial in ``var``.
    var : SymbolLike
        Variable symbol or name.
    power : int, default=1
        Nonnegative integer power of ``var``.

    Returns
    -------
    Expr
        Exact coefficient of ``var**power`` (``0`` if absent).
    """
    return E(expr).coeff(var, power)


def apart(expr: ExprLike, var: SymbolLike) -> Expr:
    """Decompose a rational expression into partial fractions in a chosen symbol.

    Parameters
    ----------
    expr : ExprLike
        Rational expression to decompose.
    var : SymbolLike
        Decomposition variable, given as a symbol or its name; other symbols
        are treated as parameters.

    Returns
    -------
    Expr
        The polynomial part plus fractions whose denominators are powers
        of square-free factors, which need not be irreducible.

    Examples
    --------
    >>> from symrs import apart, symbols
    >>> x = symbols("x")
    >>> result = apart("1/(x*(x + 1)^2)", x)
    >>> result == x**-1 - (x + 1)**-1 - (x + 1)**-2
    True
    """
    return E(expr).apart(var)


def gcd(a: ExprLike, b: ExprLike) -> Expr:
    """Compute the monic greatest common divisor of two polynomials over the rationals.

    Parameters
    ----------
    a, b : ExprLike
        Polynomials with rational coefficients.

    Returns
    -------
    Expr
        The monic GCD, or ``1`` if either input is constant (including zero).

    Examples
    --------
    >>> from symrs import gcd, symbols
    >>> x = symbols("x")
    >>> gcd("x^2 - 1", "(x - 1)^2") == x - 1
    True
    """
    return E(a).gcd(E(b))


def fraction(expr: ExprLike) -> tuple[Expr, Expr]:
    """Return ``(numerator, denominator)`` of an expression over a common denominator."""
    return E(expr).as_numer_denom()


def numer(expr: ExprLike) -> Expr:
    """Return the numerator of an expression over a common denominator."""
    return E(expr).as_numer_denom()[0]


def denom(expr: ExprLike) -> Expr:
    """Return the denominator of an expression over a common denominator."""
    return E(expr).as_numer_denom()[1]
