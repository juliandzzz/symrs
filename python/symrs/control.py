"""Exact linear and nonlinear control, robust feedback, and Hopf analysis.

Model state-space plants, certify stability and attenuation, derive local
linearizing feedback, and compute the first Lyapunov coefficient at a Hopf
point.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Union

from . import _symrs
from .core import Expr

if TYPE_CHECKING:
    from ._domain_stubs import (
        FeedbackLinearization,
        HinfFamily,
        HinfHamiltonian,
        HinfSolution,
        HopfDerivatives,
        HopfResult,
        RouthTable,
        StateSpace,
        _MechanicsModule,
    )

    _native: _MechanicsModule = _symrs._control
else:
    _native = _symrs._control
    StateSpace = _native.StateSpace
    RouthTable = _native.RouthTable
    FeedbackLinearization = _native.FeedbackLinearization
    HinfFamily = _native.HinfFamily
    HinfHamiltonian = _native.HinfHamiltonian
    HinfSolution = _native.HinfSolution
    HopfDerivatives = _native.HopfDerivatives
    HopfResult = _native.HopfResult

feedback_linearize = _native.feedback_linearize
hinf_family = _native.hinf_family
hinf_hamiltonian = _native.hinf_hamiltonian
lie_derivative = _native.lie_derivative
solve_bounded_real = _native.solve_bounded_real
solve_hinf = _native.solve_hinf

__all__ = [
    "FeedbackLinearization",
    "HinfFamily",
    "HinfHamiltonian",
    "HinfSolution",
    "HopfDerivatives",
    "HopfResult",
    "RouthTable",
    "StateSpace",
    "feedback_linearize",
    "hinf_family",
    "hinf_hamiltonian",
    "lie_derivative",
    "solve_bounded_real",
    "solve_hinf",
    "solve_lqr",
    "solve_lyapunov",
]

_Scalar = Union[Expr, str, int, Fraction]
_Matrix = Sequence[Sequence[_Scalar]]


def solve_lyapunov(a: _Matrix, q: _Matrix) -> list[list[Expr]]:
    """Solve the continuous-time Lyapunov equation AᵀP + PA + Q = 0.

    The solution is exact over rational functions and requires a
    nonsingular Lyapunov operator.

    Parameters
    ----------
    a : sequence of sequences of scalar expressions
        Square state matrix A.
    q : sequence of sequences of scalar expressions
        Right-hand term Q, the same shape as the state matrix.

    Returns
    -------
    list of lists of Expr
        Exact solution matrix P, returned as a list of rows.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.control import solve_lyapunov
    >>> solve_lyapunov([[-2]], [[8]]) == [[E(2)]]
    True
    """
    return _native.solve_lyapunov(a, q)


def solve_lqr(
    a: _Matrix, b: _Matrix, q: _Matrix, r: _Matrix
) -> tuple[list[list[Expr]], list[list[Expr]]]:
    """Compute the stabilizing continuous-time LQR solution.

    Solves the algebraic Riccati equation exactly for rational matrices
    with one or two states. A parameterized input is accepted when the
    closed-form family's stabilizing region follows from the declared
    symbol assumptions; otherwise the CARE is reported as conditional.
    The gain uses the convention u = -K x.

    Parameters
    ----------
    a : sequence of sequences of scalar expressions
        Square state matrix A.
    b : sequence of sequences of scalar expressions
        Input matrix B, with one row per state.
    q : sequence of sequences of scalar expressions
        Symmetric positive-semidefinite state cost matrix Q.
    r : sequence of sequences of scalar expressions
        Symmetric positive-definite input cost matrix R.

    Returns
    -------
    tuple of two matrices
        Riccati matrix P and feedback gain K for u = -K x, each as
        a list of rows of `Expr`.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.control import solve_lqr
    >>> solve_lqr([[0]], [[1]], [[4]], [[1]]) == ([[E(2)]], [[E(2)]])
    True
    """
    return _native.solve_lqr(a, b, q, r)
