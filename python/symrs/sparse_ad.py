"""Sparse automatic differentiation, nonlinear optimization, and ODE integration.

Build and color sparse Jacobians and Hessians, assemble and solve nonlinear
programs, emit standalone C99 or Rust kernels, and integrate compiled
Hamiltonian or general first-order systems.

Use ``StageMap`` for repeated affine windows into a decision vector. Its
Jacobian and Hessian are local until ``scatter_plan()`` builds a global CSR
layout. ``FemAssembly.compile`` reuses a weak form across simplex cells and
returns a plan that accepts new coefficients and boundary data per solve.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal, Protocol, Union

from . import _symrs
from .core import Expr

if TYPE_CHECKING:
    from ._domain_stubs import (
        FemAssembly,
        GaussLegendre4,
        KktResiduals,
        KktSystem,
        LinearSystem,
        MappedDerivative,
        MpsLinearProgram,
        NlpEvaluator,
        NlpOptions,
        NlpProblem,
        NlpSolution,
        ScatterPlan,
        SeparableHamiltonian,
        SimplexMesh,
        SparseMatrix,
        SparseMatrixEvaluator,
        SparsityPattern,
        StageArray,
        StageMap,
        StageProgram,
        WeakForm,
        _MechanicsModule,
    )

    _native: _MechanicsModule = _symrs._sparse_ad
else:
    _native = _symrs._sparse_ad
    NlpProblem = _native.NlpProblem
    MpsLinearProgram = _native.MpsLinearProgram
    NlpEvaluator = _native.NlpEvaluator
    SparseMatrixEvaluator = _native.SparseMatrixEvaluator
    KktSystem = _native.KktSystem
    SparsityPattern = _native.SparsityPattern
    SparseMatrix = _native.SparseMatrix
    FemAssembly = _native.FemAssembly
    LinearSystem = _native.LinearSystem
    MappedDerivative = _native.MappedDerivative
    ScatterPlan = _native.ScatterPlan
    SimplexMesh = _native.SimplexMesh
    StageArray = _native.StageArray
    StageMap = _native.StageMap
    StageProgram = _native.StageProgram
    WeakForm = _native.WeakForm
    GaussLegendre4 = _native.GaussLegendre4
    KktResiduals = _native.KktResiduals
    NlpOptions = _native.NlpOptions
    NlpSolution = _native.NlpSolution
    SeparableHamiltonian = _native.SeparableHamiltonian

solve_nlp = _native.solve_nlp
export_mps = _native.export_mps
parse_mps = _native.parse_mps

__all__ = [
    "FemAssembly",
    "GaussLegendre4",
    "IpoptProblemAdapter",
    "KktResiduals",
    "KktSystem",
    "LinearSystem",
    "MappedDerivative",
    "MpsLinearProgram",
    "NlpEvaluator",
    "NlpOptions",
    "NlpProblem",
    "NlpSolution",
    "ScatterPlan",
    "SeparableHamiltonian",
    "SimplexMesh",
    "SparseMatrix",
    "SparseMatrixEvaluator",
    "SparsityPattern",
    "StageArray",
    "StageMap",
    "StageProgram",
    "WeakForm",
    "color_columns",
    "export_mps",
    "generate_sparse_kernel",
    "jacobian_pattern",
    "parse_mps",
    "solve_nlp",
    "sparse_hessian",
    "sparse_jacobian",
    "star_color_hessian",
]

_Scalar = Union[Expr, str, int, Fraction]
_Variable = Union[Expr, str]


class _ArrayLike(Protocol):
    def __array__(self, *args: Any, **kwargs: Any) -> Any: ...


_FloatVector = Union[Sequence[float], _ArrayLike]


class IpoptProblemAdapter:
    """Compiled callbacks for ``cyipopt.Problem(problem_obj=...)``.

    The decision vector uses declaration order. Constraint residuals keep
    their original signs: use ``cl = cu = 0`` for equality rows (first) and
    ``cl = -inf, cu = 0`` for inequality rows. Pass variable bounds and these
    constraint bounds to ``cyipopt.Problem`` separately.

    The Jacobian traverses structural entries in row-major order. The
    Hessian uses the same ordering restricted to the lower triangle, as
    required by IPOPT. Neither SciPy nor cyipopt is needed to create or call
    the adapter; only ``scipy_jacobian_csr`` imports SciPy.
    """

    def __init__(
        self, problem: NlpProblem, *, parameters: dict[_Variable, float] | None = None
    ) -> None:
        self._evaluator = problem.compile_numeric(parameters=parameters)

    def objective(self, x: _FloatVector) -> float:
        return self._evaluator.objective(x)

    def gradient(self, x: _FloatVector) -> list[float]:
        return self._evaluator.gradient(x)

    def constraints(self, x: _FloatVector) -> list[float]:
        return self._evaluator.constraints(x)

    def jacobian(self, x: _FloatVector) -> list[float]:
        return self._evaluator.jacobian_values(x)

    def jacobianstructure(self) -> tuple[list[int], list[int]]:
        return self._evaluator.jacobian_structure()

    def hessian(
        self, x: _FloatVector, lagrange: _FloatVector, obj_factor: float
    ) -> list[float]:
        return self._evaluator.hessian_values(x, lagrange, obj_factor)

    def hessianstructure(self) -> tuple[list[int], list[int]]:
        return self._evaluator.hessian_structure()

    def scipy_jacobian_csr(self, x: _FloatVector) -> Any:
        """Return a ``scipy.sparse.csr_matrix``. SciPy is imported on demand."""
        import importlib

        csr_matrix = importlib.import_module("scipy.sparse").csr_matrix
        data, indices, indptr, shape = self._evaluator.jacobian_csr(x)
        return csr_matrix((data, indices, indptr), shape=shape)


def jacobian_pattern(
    equations: Sequence[_Scalar], coordinates: Sequence[_Variable]
) -> SparsityPattern:
    """Find the structural sparsity pattern of a Jacobian.

    The pattern uses expression dependencies to mark potential nonzeros;
    a stored position need not evaluate to a nonzero derivative.

    Parameters
    ----------
    equations : sequence of scalar expressions
        Expressions to differentiate, in row order.
    coordinates : sequence of Expr or str
        Distinct differentiation symbols, in column order.

    Returns
    -------
    SparsityPattern
        CSR positions of the potential nonzeros.

    Examples
    --------
    >>> from symrs.sparse_ad import jacobian_pattern
    >>> pattern = jacobian_pattern(["x*y", "y*z"], ["x", "y", "z"])
    >>> pattern.row_offsets, pattern.column_indices
    ([0, 2, 4], [0, 1, 1, 2])
    """
    return _native.jacobian_pattern(equations, coordinates)


def sparse_jacobian(equations: Sequence[_Scalar], coordinates: Sequence[_Variable]) -> SparseMatrix:
    """Compute an exact symbolic Jacobian using column coloring.

    Columns with disjoint row supports share a differentiation direction.
    The stored values are recovered in CSR order.

    Parameters
    ----------
    equations : sequence of scalar expressions
        Expressions to differentiate, in row order.
    coordinates : sequence of Expr or str
        Distinct differentiation symbols, in column order.

    Returns
    -------
    SparseMatrix
        Exact Jacobian values and their sparsity pattern.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.sparse_ad import sparse_jacobian
    >>> jacobian = sparse_jacobian(["x*y"], ["x", "y"])
    >>> jacobian.pattern.shape
    (1, 2)
    >>> jacobian.values == [E("y"), E("x")]
    True
    """
    return _native.sparse_jacobian(equations, coordinates)


def sparse_hessian(objective: _Scalar, coordinates: Sequence[_Variable]) -> SparseMatrix:
    """Compute the full symmetric symbolic Hessian using star coloring.

    Parameters
    ----------
    objective : Expr, str, int, or Fraction
        Scalar expression to differentiate twice.
    coordinates : sequence of Expr or str
        Distinct differentiation symbols, in row and column order.

    Returns
    -------
    SparseMatrix
        Exact Hessian values and pattern, including both symmetric
        positions of each stored off-diagonal entry.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.sparse_ad import sparse_hessian
    >>> hessian = sparse_hessian("x*y", ["x", "y"])
    >>> hessian.pattern.column_indices
    [1, 0]
    >>> hessian.values == [E(1), E(1)]
    True
    """
    return _native.sparse_hessian(objective, coordinates)


def color_columns(pattern: SparsityPattern) -> list[int]:
    """Place columns that share a row in different color groups.

    Parameters
    ----------
    pattern : SparsityPattern
        CSR matrix pattern whose columns are to be colored.

    Returns
    -------
    list of int
        One zero-based color label per column.

    Examples
    --------
    >>> from symrs.sparse_ad import color_columns, jacobian_pattern
    >>> pattern = jacobian_pattern(["x*y", "y*z"], ["x", "y", "z"])
    >>> colors = color_columns(pattern)
    >>> colors[0] == colors[2] != colors[1]
    True
    """
    return _native.color_columns(pattern)


def star_color_hessian(pattern: SparsityPattern) -> list[int]:
    """Star-color the graph of a symmetric Hessian pattern.

    Off-diagonal entries define graph edges. A star coloring gives
    adjacent vertices different colors and forbids a two-color path
    on four distinct vertices.

    Parameters
    ----------
    pattern : SparsityPattern
        Square symmetric sparsity pattern.

    Returns
    -------
    list of int
        One zero-based color label per coordinate.

    Examples
    --------
    >>> from symrs.sparse_ad import sparse_hessian, star_color_hessian
    >>> pattern = sparse_hessian("x*y + y*z", ["x", "y", "z"]).pattern
    >>> colors = star_color_hessian(pattern)
    >>> colors[0] == colors[2] != colors[1]
    True
    """
    return _native.star_color_hessian(pattern)


def generate_sparse_kernel(
    matrix: SparseMatrix,
    coordinates: Sequence[_Variable],
    name: str,
    *,
    language: Literal["c99", "rust"] = "c99",
    storage: Literal["csr", "coo"] = "csr",
) -> str:
    """Emit standalone binary64 evaluators for an exact sparse matrix.

    The generated single-point and batch functions evaluate only the
    stored entries. They use the given coordinate order for inputs
    and return values in sparse storage order.

    Parameters
    ----------
    matrix : SparseMatrix
        Exact expressions and their sparse positions.
    coordinates : sequence of Expr or str
        Symbols in positional input order, including parameters used by
        the stored expressions.
    name : str
        Identifier suffix for `symrs_sparse_<name>`; start with a
        lowercase ASCII letter and use only lowercase letters, digits,
        and underscores (at most 48 characters).
    language : {'c99', 'rust'}, optional
        Target language. The default is `"c99"`.
    storage : {'csr', 'coo'}, optional
        Emit compressed row offsets (`"csr"`, the default) or explicit
        row indices (`"coo"`).

    Returns
    -------
    str
        C99 or Rust source containing evaluation functions and sparse metadata.

    Examples
    --------
    >>> from symrs.sparse_ad import generate_sparse_kernel, sparse_jacobian
    >>> jacobian = sparse_jacobian(["x*y"], ["x", "y"])
    >>> source = generate_sparse_kernel(jacobian, ["x", "y"], "jac", storage="coo")
    >>> "symrs_sparse_jac_row_indices" in source
    True
    """
    return _native.generate_sparse_kernel(
        matrix, coordinates, name, language=language, storage=storage
    )
