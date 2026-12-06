"""Exact and numerical equation, inequality, recurrence, and optimization solvers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, overload

from ._symrs import (
    CenterManifoldJet,
    ClassicalSymbol,
    EhrhartQuasiPolynomial,
    ExactFloquet,
    FaceLattice,
    FenchelConjugate,
    FirstOrderRecurrenceSolution,
    FredholmKernel,
    FredholmSolution,
    FundamentalSolution,
    GreenKernel,
    LinearRecurrenceSolution,
    MilpResult,
    MinCostFlowResult,
    PhaseSpace,
    Polyhedron,
    PontryaginConditions,
    RealRoot,
    Reals,
    Subdifferential,
    SymbolicSet,
    TropicalMatrix,
    TropicalPolynomial,
    VariationalJet,
    VariationalProblem,
    VolterraConvolution,
    _solve_rational_set,
    analyze_dcp,
    center_manifold,
    classify_linearization,
    diophantine,
    fenchel_conjugate,
    floquet_piecewise_constant,
    heat_fundamental_solution,
    is_convex_polynomial,
    is_totally_unimodular,
    kantorovich_transport,
    laplace_fundamental_solution,
    linearize_equilibrium,
    min_cost_flow,
    nsolve,
    pontryagin_conditions,
    radical_roots,
    real_roots,
    rsolve_first_order,
    rsolve_linear,
    solve_linear_program,
    solve_milp,
    solve_polynomial,
    solve_rational_inequality,
    solve_real_system,
    solve_transcendental,
    sturm_liouville_green,
    subdifferential,
    volterra_neumann_resolvent,
)
from ._symrs import (
    linsolve as _linsolve,
)
from .core import E, Expr, ExprLike
from .formula import Eq, Relational

if TYPE_CHECKING:
    from ._math_ext_stubs import CertifiedRoot, polyhedral_homotopy
    from ._symrs import SolveDomain, SolveResult, SymbolLike
else:
    from ._symrs import CertifiedRoot, polyhedral_homotopy

__all__ = [
    "CenterManifoldJet",
    "CertifiedRoot",
    "ClassicalSymbol",
    "EhrhartQuasiPolynomial",
    "ExactFloquet",
    "FaceLattice",
    "FenchelConjugate",
    "FirstOrderRecurrenceSolution",
    "FredholmKernel",
    "FredholmSolution",
    "FundamentalSolution",
    "GreenKernel",
    "LinearRecurrenceSolution",
    "MilpResult",
    "MinCostFlowResult",
    "PhaseSpace",
    "Polyhedron",
    "PontryaginConditions",
    "RealRoot",
    "Reals",
    "Subdifferential",
    "SymbolicSet",
    "TropicalMatrix",
    "TropicalPolynomial",
    "VariationalJet",
    "VariationalProblem",
    "VolterraConvolution",
    "analyze_dcp",
    "center_manifold",
    "classify_linearization",
    "diophantine",
    "fenchel_conjugate",
    "floquet_piecewise_constant",
    "heat_fundamental_solution",
    "is_convex_polynomial",
    "is_totally_unimodular",
    "kantorovich_transport",
    "laplace_fundamental_solution",
    "linearize_equilibrium",
    "linsolve",
    "min_cost_flow",
    "nsolve",
    "polyhedral_homotopy",
    "pontryagin_conditions",
    "radical_roots",
    "real_roots",
    "rsolve_first_order",
    "rsolve_linear",
    "solve",
    "solve_linear_program",
    "solve_milp",
    "solve_polynomial",
    "solve_rational_inequality",
    "solve_real_system",
    "solve_transcendental",
    "solveset",
    "sturm_liouville_green",
    "subdifferential",
    "volterra_neumann_resolvent",
]


def linsolve(
    equations: ExprLike | Eq | Sequence[ExprLike | Eq],
    vars: SymbolLike | Sequence[SymbolLike] | None = None,
) -> list[dict[Expr, Expr]]:
    """Solve a linear system with exact rational or rational-parameter coefficients.

    Parameter-only domain guards (such as those attached by `cancel` or
    division by parameters) are stripped before Gaussian elimination.
    """
    items = (
        equations
        if isinstance(equations, Sequence) and not isinstance(equations, str)
        else (equations,)
    )
    expressions = [eq.as_expr() if isinstance(eq, Eq) else E(eq) for eq in items]
    if vars is None:
        vars = sorted({sym for expr in expressions for sym in expr.free_symbols()}, key=str)
    return _linsolve(expressions, vars)


@overload
def solve(
    equations: ExprLike | Eq | Sequence[ExprLike | Eq],
    vars: SymbolLike | Sequence[SymbolLike] | None = None,
    *,
    domain: SolveDomain = None,
    dict: Literal[True] = True,
) -> SolveResult: ...


@overload
def solve(
    equations: ExprLike | Eq | Sequence[ExprLike | Eq],
    vars: SymbolLike | Sequence[SymbolLike] | None = None,
    *,
    domain: SolveDomain = None,
    dict: Literal[False],
) -> list[Expr | RealRoot] | list[tuple[Expr | RealRoot, ...]]: ...


def solve(
    equations: ExprLike | Eq | Sequence[ExprLike | Eq],
    vars: SymbolLike | Sequence[SymbolLike] | None = None,
    *,
    domain: SolveDomain = None,
    dict: bool = True,
) -> SolveResult | list[Expr | RealRoot] | list[tuple[Expr | RealRoot, ...]]:
    """Find exact solutions to supported equations or systems.

    Parameters
    ----------
    equations : ExprLike, Eq, or sequence of ExprLike or Eq
        One equation or a sequence of equations; bare expressions are taken
        to equal zero.
    vars : SymbolLike or sequence of SymbolLike, optional
        Symbols to solve for. If omitted, use all free symbols in name order.
    domain : SolveDomain, optional
        Pass ``Reals`` to restrict solutions to real values, or omit to solve
        over the complex numbers.
    dict : bool, default=True
        When ``True`` (default), return a list of ``{var: value}`` mappings.
        When ``False``, return a list of values for one variable or a list
        of tuples in variable order for multiple variables.

    Returns
    -------
    list of dict or list of values/tuples
        One entry per solution. An empty list means no solutions were found.
        Use `solveset` for univariate infinite real solution sets.
        A supported real quadratic graph, such as a circle, returns branches
        in terms of a free coordinate; each branch carries its domain conditions.

    Examples
    --------
    >>> from symrs import solve, symbols
    >>> x, y = symbols("x", "y")
    >>> solve(["x + y - 3", "x - y - 1"]) == [{x: 2, y: 1}]
    True
    >>> solve(x**2 - 4, x, dict=False) == [-2, 2]
    True
    """
    items = (
        equations
        if isinstance(equations, Sequence) and not isinstance(equations, str)
        else (equations,)
    )
    expressions = [eq.as_expr() if isinstance(eq, Eq) else E(eq) for eq in items]
    if vars is None:
        vars = sorted({symbol for expr in expressions for symbol in expr.free_symbols()}, key=str)
    return Expr.solve(expressions, vars, domain, dict=dict)


def solveset(equation_or_inequality: ExprLike | Relational, var: SymbolLike) -> SymbolicSet:
    """Find the real solution set of a supported univariate relation.

    Parameters
    ----------
    equation_or_inequality : ExprLike or Relational
        Relation to solve. An expression without a relation is taken to
        equal zero.
        In addition to rational comparisons, supported relations include
        absolute values and principal square roots of rational functions.
    var : SymbolLike
        Variable to solve for, given as a symbol or its name.

    Returns
    -------
    SymbolicSet
        The real solution set, represented without enumerating intervals or
        periodic families.

    Examples
    --------
    >>> from symrs import solveset, symbols
    >>> x = symbols("x")
    >>> interval = solveset(x**2 - 1 < 0, x)
    >>> interval.contains(0), interval.contains(1)
    (True, False)
    """
    if isinstance(equation_or_inequality, Relational):
        expr = equation_or_inequality.lhs - equation_or_inequality.rhs
        if equation_or_inequality.op != "==":
            return _solve_rational_set(expr, var, equation_or_inequality.op)
    else:
        expr = E(equation_or_inequality)
    try:
        return solve_transcendental(expr, var)
    except NotImplementedError:
        return _solve_rational_set(expr, var, "==")
