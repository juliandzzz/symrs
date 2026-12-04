"""Exact and numerical equation, inequality, recurrence, and optimization solvers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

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
    symbol,
    volterra_neumann_resolvent,
)
from ._symrs import (
    linsolve as _linsolve,
)
from .core import E, Expr, ExprLike
from .formula import Eq, Relational

if TYPE_CHECKING:
    from ._symrs import SolveDomain, SolveResult, SymbolLike

__all__ = [
    "CenterManifoldJet",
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


def solve(
    equations: ExprLike | Eq | Sequence[ExprLike | Eq],
    vars: SymbolLike | Sequence[SymbolLike] | None = None,
    *,
    domain: SolveDomain = None,
) -> SolveResult:
    """Find exact solutions to supported equations or systems.

    Parameters
    ----------
    equations : ExprLike, Eq, or sequence of ExprLike or Eq
        One equation or a sequence of equations; bare expressions are taken
        to equal zero.
    vars : SymbolLike or sequence of SymbolLike, optional
        Symbols to solve for. If omitted, use all free symbols in name order.
    domain : SolveDomain, optional
        Pass ``Reals`` to restrict solutions to real values, or omit to use
        the default domain.

    Returns
    -------
    list of dict
        One mapping per solution, from each solved-for symbol to an ``Expr``
        or a certified ``RealRoot``. An empty list means no solutions were
        found. Use `solveset` for univariate infinite real solution sets.

    Examples
    --------
    >>> from symrs import solve, symbols
    >>> x, y = symbols("x", "y")
    >>> solve(["x + y - 3", "x - y - 1"]) == [{x: 2, y: 1}]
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
    try:
        return Expr.solve(expressions, vars, domain)
    except ValueError as polynomial_error:
        if len(expressions) != 1:
            raise
        if isinstance(vars, (str, Expr)):
            var = vars
        elif isinstance(vars, Sequence) and len(vars) == 1:
            var = vars[0]
        else:
            raise
        try:
            result = solve_transcendental(expressions[0], var).as_dict()
        except NotImplementedError:
            raise polynomial_error from None
        if result["kind"] == "empty":
            return []
        if result["kind"] == "finite":
            key = symbol(var) if isinstance(var, str) else var
            return [{key: value} for value in result["elements"]]
        raise ValueError(
            "solve cannot return an infinite solution set; use solveset(eq, var)"
        ) from None


def solveset(equation_or_inequality: ExprLike | Relational, var: SymbolLike) -> SymbolicSet:
    """Find the real solution set of a supported univariate equation or rational inequality.

    Parameters
    ----------
    equation_or_inequality : ExprLike or Relational
        Relation to solve. An expression without a relation is taken to
        equal zero.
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
