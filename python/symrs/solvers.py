"""Exact and numerical equation, inequality, recurrence, and optimization solvers."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Literal, overload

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
    LinearProgramSolution,
    LinearRecurrenceSolution,
    MilpResult,
    MinCostFlowResult,
    ParametricBasisCertificate,
    ParametricLpChamber,
    ParametricLpLimits,
    ParametricLpSolution,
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
    _radical_roots,
    _rsolve_first_order,
    _rsolve_linear,
    _solve_rational_set,
    analyze_dcp,
    center_manifold,
    certify_parametric_basis,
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
    real_roots,
    solve_linear_program,
    solve_milp,
    solve_parametric_lp,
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
from .core import Assumptions, E, Expr, ExprLike, _active_assumptions
from .formula import Eq, Relational

if TYPE_CHECKING:
    from ._math_ext_stubs import CertifiedRoot, polyhedral_homotopy
    from ._symrs import ExprLike as _Exact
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
    "LinearProgramSolution",
    "LinearRecurrenceSolution",
    "MilpResult",
    "MinCostFlowResult",
    "ParametricBasisCertificate",
    "ParametricLpChamber",
    "ParametricLpLimits",
    "ParametricLpSolution",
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
    "certify_parametric_basis",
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
    "rsolve",
    "solve",
    "solve_linear_program",
    "solve_milp",
    "solve_parametric_lp",
    "solve_polynomial",
    "solve_rational_inequality",
    "solve_real_system",
    "solve_transcendental",
    "solveset",
    "sturm_liouville_green",
    "subdifferential",
    "volterra_neumann_resolvent",
]


@overload
def radical_roots(
    coefficients: Iterable[ExprLike], assumptions: Assumptions | None, /,
) -> list[tuple[Expr, int]] | None: ...


@overload
def radical_roots(
    coefficients: Iterable[ExprLike], *, assumptions: Assumptions | None = None,
) -> list[tuple[Expr, int]] | None: ...


@overload
def radical_roots(
    coefficients: ExprLike, var: SymbolLike, *, assumptions: Assumptions | None = None,
) -> list[tuple[Expr, int]] | None: ...


def radical_roots(
    coefficients: Iterable[ExprLike] | ExprLike,
    var: SymbolLike | Assumptions | None = None,
    *,
    assumptions: Assumptions | None = None,
) -> list[tuple[Expr, int]] | None:
    """Find exact radical roots with multiplicities for degrees one through four.

    Pass coefficients in ascending degree order, or a polynomial expression
    followed by its variable. Explicit assumptions override an enclosing
    ``assuming`` block when choosing real branches. Unsupported inputs return None.

    >>> from symrs import S, radical_roots
    >>> x = S("x")
    >>> radical_roots((x - 1)**2, x) == radical_roots([1, -2, 1]) == [(1, 2)]
    True
    """
    if isinstance(var, Assumptions):
        if assumptions is not None:
            raise TypeError("assumptions supplied twice")
        assumptions, var = var, None
    if assumptions is None:
        assumptions = _active_assumptions.get()
    if isinstance(coefficients, Iterable) and not isinstance(coefficients, (Expr, str)):
        if var is not None:
            raise TypeError("var is only valid for a polynomial expression")
        return _radical_roots([E(value) for value in coefficients], None, assumptions)
    if var is None:
        raise TypeError("var is required for a polynomial expression")
    return _radical_roots(E(coefficients), var, assumptions)


@overload
def rsolve(
    coeffs: Iterable[_Exact],
    forcing: _Exact,
    var: SymbolLike,
    initial_conditions: Iterable[tuple[int, _Exact]] | dict[int, _Exact] | None = None,
) -> LinearRecurrenceSolution: ...


@overload
def rsolve(
    p_next: _Exact, p_curr: _Exact, rhs: _Exact, var: SymbolLike, a0: _Exact | None = None,
) -> FirstOrderRecurrenceSolution: ...


def rsolve(*args: Any, **kwargs: Any) -> LinearRecurrenceSolution | FirstOrderRecurrenceSolution:
    """Solve a scalar recurrence exactly.

    ``rsolve(coeffs, forcing, var, initial_conditions=None)`` solves
    ``sum(coeffs[j] * a(n+j)) = forcing`` for constant rational coefficients.
    Give initial values as a dict or pairs of indices and values; indices need
    not be consecutive. Forcing may include polynomial times exponential terms.

    ``rsolve(p_next, p_curr, rhs, var, a0=None)`` solves
    ``p_next*a(n+1) + p_curr*a(n) = rhs`` for rational functions of ``var``.
    The solution evaluates at nonnegative indices through nonsingular steps.
    Unspecified initial values remain arbitrary constants in either form.

    >>> from symrs import S, rsolve
    >>> n = S("n")
    >>> rsolve([-1, -1, 1], 0, n, {0: 0, 1: 1}).value_at(6) == 8
    True
    >>> rsolve(1, -(n + 2), 0, n, a0=1).value_at(3) == 24
    True
    """
    if "coeffs" in kwargs or (
        args and isinstance(args[0], Iterable) and not isinstance(args[0], Expr)
    ):
        return _rsolve_linear(*args, **kwargs)
    return _rsolve_first_order(*args, **kwargs)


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
    values: Literal[False] = False,
) -> SolveResult: ...


@overload
def solve(
    equations: ExprLike | Eq,
    vars: SymbolLike | None = None,
    *,
    domain: SolveDomain = None,
    values: Literal[True],
) -> list[Expr | RealRoot]: ...


@overload
def solve(
    equations: ExprLike | Eq,
    vars: SymbolLike | None = None,
    *,
    domain: SolveDomain = None,
    values: bool,
) -> SolveResult | list[Expr | RealRoot]: ...


def solve(
    equations: ExprLike | Eq | Sequence[ExprLike | Eq],
    vars: SymbolLike | Sequence[SymbolLike] | None = None,
    *,
    domain: SolveDomain = None,
    values: bool = False,
) -> SolveResult | list[Expr | RealRoot]:
    """Find exact solutions to supported equations or systems.

    By default, return one ``{symbol: value}`` dictionary per solution.

    Parameters
    ----------
    equations : ExprLike, Eq, or sequence of ExprLike or Eq
        One equation or a sequence of equations; bare expressions are taken
        to equal zero.
    vars : SymbolLike or sequence of SymbolLike, optional
        Symbols to solve for. If omitted, use all free symbols in name order.
    domain : Reals, optional
        Pass ``Reals`` to restrict solutions to real values.
    values : bool, optional
        Return a flat list of roots for one equation and one variable.

    Returns
    -------
    list of dict[Expr, Expr | RealRoot] or list of Expr | RealRoot
        Solution dictionaries or, with ``values=True``, individual roots.
        An empty list means no solutions were found.
        Use `solveset` for univariate infinite real solution sets.
        A supported real quadratic graph, such as a circle, returns branches
        in terms of a free coordinate; each branch carries its domain conditions.

    Examples
    --------
    >>> from symrs import S, solve
    >>> x, y = S("x", "y")
    >>> solve(["x + y - 3", "x - y - 1"]) == [{x: 2, y: 1}]
    True
    >>> solve(x**2 - 4, x, values=True) == [-2, 2]
    True
    """
    if isinstance(equations, Sequence) and not isinstance(equations, str):
        if values:
            raise TypeError("values=True requires a single equation")
        items = equations
    else:
        items = (equations,)
    expressions = [eq.as_expr() if isinstance(eq, Eq) else E(eq) for eq in items]
    if vars is None:
        symbols = sorted({sym for expr in expressions for sym in expr.free_symbols()}, key=str)
        if values and len(symbols) != 1:
            raise ValueError("values=True requires exactly one variable")
        vars = symbols[0] if values else symbols
    if values and not isinstance(vars, (Expr, str)):
        raise TypeError("values=True requires a single symbol or symbol name")
    rows = Expr.solve(expressions, vars, domain)
    if values:
        return [value for row in rows for value in row.values()]
    return rows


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
    >>> from symrs import S, solveset
    >>> x = S("x")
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
