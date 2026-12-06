"""Exact canonicalization and identity tests for abstract-index tensors."""

from __future__ import annotations

from fractions import Fraction

import pytest
from symrs.tensor import (
    Index,
    SignedPermutation,
    TensorFactor,
    TensorHead,
    TensorProduct,
    TensorSum,
    Variance,
    canonicalize_tensor_expr,
)


def test_canonicalize_applies_signed_symmetries_and_renames_dummy_indices() -> None:
    down, up = Variance.Covariant, Variance.Contravariant
    antisymmetric = TensorHead("A", [down, down], [SignedPermutation([1, 0], -1)])
    a, b = Index.covariant("a"), Index("b", down)
    ab = TensorProduct([TensorFactor(antisymmetric, [a, b])])
    ba = TensorProduct([TensorFactor(antisymmetric, [b, a])])
    assert canonicalize_tensor_expr(TensorSum([(1, ab), (1, ba)])).is_zero()

    u, v = TensorHead("u", [down]), TensorHead("v", [up])

    def contraction(name: str) -> TensorProduct:
        return TensorProduct(
            [
                TensorFactor(u, [Index.covariant(name)]),
                TensorFactor(v, [Index.contravariant(name)]),
            ]
        )

    exact = Fraction(10**80 + 1, 7)
    result = canonicalize_tensor_expr(TensorSum([(exact, contraction("i")), (1, contraction("j"))]))
    [(coefficient, product)] = result.terms
    assert coefficient == exact + 1
    assert isinstance(coefficient, Fraction)
    assert product.free_indices == []
    assert all(factor.indices[0].name is None for factor in product.factors)


def test_canonicalize_reduces_first_bianchi_and_retains_free_indices() -> None:
    riemann = TensorHead.riemann("R")
    permutations = ["abcd", "acdb", "adbc"]
    sum_ = TensorSum(
        (Fraction(1, 7), TensorProduct([TensorFactor(riemann, [Index.covariant(i) for i in p])]))
        for p in permutations
    )

    result = canonicalize_tensor_expr(sum_)
    assert result.is_zero()
    assert [index.name for index in result.free_indices] == ["a", "b", "c", "d"]
    assert canonicalize_tensor_expr(result) == result


def test_canonicalize_schouten_depends_on_fixed_dimension() -> None:
    heads = [TensorHead(name, [Variance.Covariant]) for name in "uvw"]
    sum_ = TensorSum(
        (
            sign,
            TensorProduct(
                [TensorFactor(head, [Index.covariant(index)]) for head, index in zip(heads, names)]
            ),
        )
        for sign, names in [
            (1, "abc"),
            (-1, "acb"),
            (-1, "bac"),
            (1, "bca"),
            (1, "cab"),
            (-1, "cba"),
        ]
    )

    assert canonicalize_tensor_expr(sum_, dimension=2).is_zero()
    assert not canonicalize_tensor_expr(sum_, dimension=3).is_zero()
    with pytest.raises(ValueError, match="dimension must be positive"):
        canonicalize_tensor_expr(sum_, dimension=0)
