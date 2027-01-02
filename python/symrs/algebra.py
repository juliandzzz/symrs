"""Symbolic algebra, matrix operations, and vector calculus."""

from __future__ import annotations

from collections.abc import Iterable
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
    _apart_over_extension,
    _factor_mod_prime,
    batch_parse_rational_polynomial,
    curl,
    divergence,
    gradient,
    groebner,
    hermite_normal_form,
    hessian,
    jacobian,
    jordan_normal_form,
    laplacian,
    minimal_polynomial,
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
    from ._math_ext_stubs import (
        Associahedron,
        BirkhoffDecomposition,
        BSeries,
        ClusterLaurentPolynomial,
        ClusterSeed,
        CoxeterElement,
        CoxeterGroup,
        DecoratedTree,
        ExchangeGraph,
        ExchangeMatrix,
        HeckeAlgebra,
        HeckeElement,
        HopfRootedTree,
        MacdonaldPolynomial,
        NSym,
        QSym,
        RungeKuttaTableau,
        SymmetricFunction,
        birkhoff_decompose,
        hall_littlewood_p,
        littlewood_richardson,
        macdonald_p,
        shuffle_product,
        skew_schur,
    )
    from ._symrs import ExtensionLike, SymbolLike
else:
    from ._symrs import (
        Associahedron,
        BirkhoffDecomposition,
        BSeries,
        ClusterLaurentPolynomial,
        ClusterSeed,
        CoxeterElement,
        CoxeterGroup,
        DecoratedTree,
        ExchangeGraph,
        ExchangeMatrix,
        HeckeAlgebra,
        HeckeElement,
        HopfRootedTree,
        MacdonaldPolynomial,
        NSym,
        QSym,
        RungeKuttaTableau,
        SymmetricFunction,
        birkhoff_decompose,
        hall_littlewood_p,
        littlewood_richardson,
        macdonald_p,
        shuffle_product,
        skew_schur,
    )

__all__ = [
    "AlgebraicExtension",
    "AlgebraicRoot",
    "Associahedron",
    "BSeries",
    "BirkhoffDecomposition",
    "BraidedFusionCategory",
    "CharacterTable",
    "ClusterLaurentPolynomial",
    "ClusterSeed",
    "CoordSystem",
    "CoxeterElement",
    "CoxeterGroup",
    "CycleIndex",
    "DecoratedTree",
    "Egf",
    "EnvelopingAlgebra",
    "ExchangeGraph",
    "ExchangeMatrix",
    "FiniteGroup",
    "FiniteRelation",
    "FormalContext",
    "FusionRing",
    "GaloisConnection",
    "Grassmann",
    "HeckeAlgebra",
    "HeckeElement",
    "HeytingAlgebra",
    "HopfAlgebra",
    "HopfRootedTree",
    "Lattice",
    "LieSuperalgebra",
    "M",
    "MacdonaldPolynomial",
    "Matrix",
    "ModularData",
    "NSym",
    "Ogf",
    "Permutation",
    "PlaneCurve",
    "PlaneSingularity",
    "Polynomial",
    "Poset",
    "ProjectiveIntersection",
    "PuiseuxBranch",
    "QSym",
    "RationalPolynomial",
    "RungeKuttaTableau",
    "SingularityTransfer",
    "SpeciesCycleIndex",
    "SuperMatrix",
    "SymmetricFunction",
    "UqSl2",
    "apart",
    "batch_parse_rational_polynomial",
    "birkhoff_decompose",
    "cancel",
    "coeff",
    "collect",
    "curl",
    "denom",
    "divergence",
    "expand",
    "factor",
    "fraction",
    "gcd",
    "gradient",
    "groebner",
    "hall_littlewood_p",
    "hermite_normal_form",
    "hessian",
    "jacobian",
    "jordan_normal_form",
    "laplacian",
    "littlewood_richardson",
    "macdonald_p",
    "minimal_polynomial",
    "numer",
    "polynomial",
    "projective_curve_intersection",
    "projective_plane_genus",
    "q_clebsch_gordan",
    "q_number",
    "q_serre_relations",
    "quantum_r_matrix",
    "rational_canonical_form",
    "shuffle_product",
    "singularity_transfer",
    "skew_schur",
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
    >>> from symrs import expand, S
    >>> x = S("x")
    >>> expand("(x + 1)^2") == x**2 + 2*x + 1
    True
    """
    return E(expr).expand()


def factor(
    expr: ExprLike,
    var: SymbolLike | None = None,
    *,
    extension: ExtensionLike | None = None,
    modulus: int | None = None,
) -> Expr:
    """Factor a polynomial over the rationals, a number field, or a prime field.

    Parameters
    ----------
    expr : ExprLike
        Polynomial to factor.
    var : SymbolLike, optional
        If given, require the polynomial to be in this variable alone.
    extension : ExtensionLike, optional
        An algebraic extension, root, algebraic expression, or iterable of
        these. Omit to factor over the rationals.
    modulus : int, optional
        Prime characteristic for univariate factorization (prime up to
        ``2**63 - 1``, with square-free polynomial degree at most 64 after
        reduction; default rational factorization supports degree up to 256).
        Cannot be combined with an algebraic extension. The result uses
        centered integer representatives; reconstruction is modulo this prime.

    Returns
    -------
    Expr
        The polynomial as a product of factors over the selected field.

    Examples
    --------
    >>> from symrs import factor, S
    >>> x = S("x")
    >>> factor("x^2 - 1") == (x - 1)*(x + 1)
    True
    """
    if modulus is not None:
        if extension is not None:
            raise ValueError("factor cannot combine modulus with an algebraic extension")
        return _factor_mod_prime(E(expr), var, modulus)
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
        Reduced expression. Only ``conditions=False`` can fill holes from the
        original denominator.

    Examples
    --------
    >>> from symrs import cancel, S
    >>> x = S("x")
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


def apart(
    expr: ExprLike, var: SymbolLike | Iterable[SymbolLike], *, extension: ExtensionLike | None = None
) -> Expr:
    """Decompose a rational expression in one variable or several in order.

    Parameters
    ----------
    expr : ExprLike
        Rational expression to decompose.
    var : SymbolLike or iterable of SymbolLike
        A symbol, its name, or an ordered iterable of either. Other symbols
        are treated as parameters.
    extension : ExtensionLike or None, optional
        Decompose over the algebraic field generated by these extensions, as
        in ``factor``. This mode requires a single variable and univariate input.

    Returns
    -------
    Expr
        The polynomial part plus fractions with powered polynomial factors
        in their denominators. In the presence of parameters, additional
        guards exclude values at which generic poles coalesce.

    Examples
    --------
    >>> from symrs import apart, S
    >>> x = S("x")
    >>> result = apart("1/(x*(x + 1)^2)", x)
    >>> result == x**-1 - (x + 1)**-1 - (x + 1)**-2
    True
    """
    expression = E(expr)
    if extension is None:
        return expression.apart(var)
    if not isinstance(var, (str, Expr)):
        raise ValueError("apart over an extension requires a single variable")
    return _apart_over_extension(expression, var, extension)


def gcd(a: ExprLike, b: ExprLike) -> Expr:
    """Compute the monic greatest common divisor of two polynomials.

    Parameters
    ----------
    a, b : ExprLike
        Polynomials over the rationals, or univariate polynomials whose
        coefficients use supported square roots and the imaginary unit.

    Returns
    -------
    Expr
        The monic GCD. ``gcd(0, 0)`` is zero; with exactly one zero input,
        the result is the monic associate of the nonzero input.

    Examples
    --------
    >>> from symrs import gcd, S
    >>> x = S("x")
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
