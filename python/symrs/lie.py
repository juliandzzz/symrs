"""Finite-dimensional Lie algebra representations in Dynkin-label coordinates.

Use zero-based Dynkin diagram nodes when selecting fundamental representations.
Casimirs and indices use the normalization in which long roots have length
squared two. Multiplicities are exact integers.

Use ``Irrep.branch_orthogonal_stabilizer()`` for the nonregular restriction
from type D to the type B stabilizer of a unit vector. ``RegularEmbedding``
is reserved for regular embeddings.

Examples
--------
>>> from symrs.lie import SimpleLieAlgebra
>>> algebra = SimpleLieAlgebra("A2")
>>> algebra.cartan_matrix
[[2, -1], [-1, 2]]
>>> algebra.dimension
8
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import _symrs

if TYPE_CHECKING:
    from ._domain_stubs import (
        Branch,
        Irrep,
        RegularEmbedding,
        Root,
        SimpleLieAlgebra,
        _LieModule,
    )

    _impl: _LieModule = _symrs._lie
else:
    _impl = _symrs._lie
    Branch = _impl.Branch
    Irrep = _impl.Irrep
    RegularEmbedding = _impl.RegularEmbedding
    Root = _impl.Root
    SimpleLieAlgebra = _impl.SimpleLieAlgebra


__all__ = [
    "Branch",
    "Irrep",
    "RegularEmbedding",
    "Root",
    "SimpleLieAlgebra",
    "branching_rule",
    "tensor_product",
]


def tensor_product(left: Irrep, right: Irrep) -> list[tuple[Irrep, int]]:
    """Decompose a tensor product into irreducible representations.

    Both factors must belong to the same simple Lie algebra. The dimensions
    of the summands, weighted by multiplicity, add up to the product of the
    input dimensions.

    Parameters
    ----------
    left, right : Irrep
        The two factors of the tensor product.

    Returns
    -------
    list of (Irrep, int) pairs
        Each irreducible summand and its multiplicity.

    Examples
    --------
    >>> from symrs.lie import Irrep, SimpleLieAlgebra, tensor_product
    >>> doublet = Irrep.fundamental(SimpleLieAlgebra.A(1), 0)
    >>> sorted((part.dimension, copies) for part, copies in tensor_product(doublet, doublet))
    [(1, 1), (3, 1)]
    """
    return _impl.tensor_product(left, right)


def branching_rule(irrep: Irrep, embedding: RegularEmbedding) -> list[Branch]:
    """Restrict an irreducible representation along a regular embedding.

    Parameters
    ----------
    irrep : Irrep
        Representation of the source algebra.
    embedding : RegularEmbedding
        Projection onto semisimple factors and any central charge
        directions.

    Returns
    -------
    list of Branch
        The restricted summands with their central charges and
        multiplicities.

    Examples
    --------
    >>> from symrs.lie import Irrep, RegularEmbedding, SimpleLieAlgebra, branching_rule
    >>> algebra = SimpleLieAlgebra.A(4)
    >>> defining = Irrep.fundamental(algebra, 0)
    >>> parts = branching_rule(defining, RegularEmbedding.su5_to_sm())
    >>> sorted((part.dimension, part.charges[0]) for part in parts)
    [(2, -3), (3, 2)]
    """
    return _impl.branching_rule(irrep, embedding)
