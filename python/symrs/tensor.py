"""Coordinate-free abstract-index tensor algebra, covariant calculus, and canonicalization.

Define abstract tensor heads with named covariant/contravariant indices,
slot permutation symmetries, and canonicalize linear combinations using
Butler-Portugal slot symmetries, dummy-index renaming, Riemann Bianchi
identities, and optional fixed-dimension Schouten identities.

Covariant derivatives, torsion-free and torsionful connections, scalar
integration by parts, and tensor parity are available through `Grading`,
`CovariantDerivative`, `CovariantFactor`, `CovariantTerm`, `CovariantExpr`,
and `CovariantConnection`.

Examples
--------
>>> from symrs.tensor import (
...     Index, SignedPermutation, TensorFactor, TensorHead,
...     TensorProduct, TensorSum, Variance, canonicalize_tensor_expr,
... )
>>> lower = Variance.Covariant
>>> skew = TensorHead("A", [lower, lower], [SignedPermutation([1, 0], -1)])
>>> i, j = Index.covariant("i"), Index.covariant("j")
>>> a_ij = TensorProduct([TensorFactor(skew, [i, j])])
>>> a_ji = TensorProduct([TensorFactor(skew, [j, i])])
>>> canonicalize_tensor_expr(TensorSum([(1, a_ij), (1, a_ji)])).is_zero()
True
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import _symrs

if TYPE_CHECKING:
    from ._domain_stubs import (
        CovariantConnection,
        CovariantDerivative,
        CovariantExpr,
        CovariantFactor,
        CovariantTerm,
        Grading,
        Index,
        SignedPermutation,
        SignedPermutationGroup,
        TensorFactor,
        TensorHead,
        TensorProduct,
        TensorSum,
        Variance,
        YoungProjector,
        YoungTableau,
        _TensorModule,
    )

    _impl: _TensorModule = _symrs._tensor
else:
    _impl = _symrs._tensor
    CovariantConnection = _impl.CovariantConnection
    CovariantDerivative = _impl.CovariantDerivative
    CovariantExpr = _impl.CovariantExpr
    CovariantFactor = _impl.CovariantFactor
    CovariantTerm = _impl.CovariantTerm
    Grading = _impl.Grading
    Index = _impl.Index
    SignedPermutation = _impl.SignedPermutation
    SignedPermutationGroup = _impl.SignedPermutationGroup
    TensorFactor = _impl.TensorFactor
    TensorHead = _impl.TensorHead
    TensorProduct = _impl.TensorProduct
    TensorSum = _impl.TensorSum
    Variance = _impl.Variance
    YoungProjector = _impl.YoungProjector
    YoungTableau = _impl.YoungTableau

__all__ = [
    "CovariantConnection",
    "CovariantDerivative",
    "CovariantExpr",
    "CovariantFactor",
    "CovariantTerm",
    "Grading",
    "Index",
    "SignedPermutation",
    "SignedPermutationGroup",
    "TensorFactor",
    "TensorHead",
    "TensorProduct",
    "TensorSum",
    "Variance",
    "YoungProjector",
    "YoungTableau",
    "canonicalize_tensor_expr",
]


def canonicalize_tensor_expr(expression: TensorSum, *, dimension: int | None = None) -> TensorSum:
    """Reduce a rational abstract-index tensor sum to canonical form.

    The reduction uses slot symmetries, dummy-index renaming, and the
    first Bianchi identity for Riemann tensor heads. The result retains
    its free indices even when the sum reduces to zero.

    Parameters
    ----------
    expression : TensorSum
        Rational linear combination of tensor products with common free indices.
    dimension : int or None, optional
        Positive fixed dimension in which to also impose Schouten identities.

    Returns
    -------
    TensorSum
        Canonical representative of the input sum.

    Examples
    --------
    >>> from symrs.tensor import (
    ...     Index, SignedPermutation, TensorFactor, TensorHead,
    ...     TensorProduct, TensorSum, Variance, canonicalize_tensor_expr,
    ... )
    >>> lower = Variance.Covariant
    >>> skew = TensorHead("A", [lower, lower], [SignedPermutation([1, 0], -1)])
    >>> i, j = Index.covariant("i"), Index.covariant("j")
    >>> a_ij = TensorProduct([TensorFactor(skew, [i, j])])
    >>> a_ji = TensorProduct([TensorFactor(skew, [j, i])])
    >>> canonicalize_tensor_expr(TensorSum([(1, a_ij), (1, a_ji)])).is_zero()
    True
    """
    return _impl.canonicalize_tensor_expr(expression, dimension=dimension)
