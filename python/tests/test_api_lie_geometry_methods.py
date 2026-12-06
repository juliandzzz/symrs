"""Regression tests for methods on native Lie and geometry types."""

from fractions import Fraction

import pytest
from symrs import Symbol
from symrs.lie import (
    Irrep,
    RegularEmbedding,
    SimpleLieAlgebra,
    branching_rule,
    tensor_product,
)
from symrs.real_geometry import SosCertificate, verify_sos_certificate
from symrs.tensor import (
    Index,
    TensorFactor,
    TensorHead,
    TensorProduct,
    TensorSum,
    Variance,
    canonicalize_tensor_expr,
)


def test_irrep_tensor_product_method_and_operator() -> None:
    doublet = Irrep.fundamental(SimpleLieAlgebra.A(1), 0)

    decomposition = doublet.tensor_product(other=doublet)

    assert {tuple(irrep.highest_weight): count for irrep, count in decomposition} == {
        (2,): 1,
        (0,): 1,
    }
    assert doublet * doublet == decomposition
    assert tensor_product(doublet, doublet) == decomposition


def test_irrep_tensor_product_rejects_mismatched_algebras() -> None:
    left = Irrep.adjoint(SimpleLieAlgebra.A(1))
    right = Irrep.adjoint(SimpleLieAlgebra.A(2))

    with pytest.raises(ValueError, match="different source Lie algebras"):
        left.tensor_product(right)
    with pytest.raises(ValueError, match="different source Lie algebras"):
        _ = left * right


def test_irrep_branch_retains_central_charges_and_multiplicities() -> None:
    defining = Irrep.fundamental(SimpleLieAlgebra.A(4), 0)
    embedding = RegularEmbedding.su5_to_sm()

    branches = defining.branch(embedding=embedding)

    assert {
        (branch.dimension, tuple(branch.charges), branch.multiplicity) for branch in branches
    } == {(2, (-3,), 1), (3, (2,), 1)}
    assert branching_rule(defining, embedding) == branches


def test_tensor_sum_canonicalize_respects_dimension_and_free_indices() -> None:
    heads = [TensorHead(name, [Variance.Covariant]) for name in "uvw"]
    signed_indices = [(1, "abc"), (-1, "acb"), (-1, "bac"), (1, "bca"), (1, "cab"), (-1, "cba")]
    expression = TensorSum(
        (
            sign,
            TensorProduct(
                [TensorFactor(head, [Index.covariant(index)]) for head, index in zip(heads, names)]
            ),
        )
        for sign, names in signed_indices
    )

    reduced = expression.canonicalize(dimension=2)

    assert reduced.is_zero()
    assert reduced.free_indices == expression.free_indices
    assert canonicalize_tensor_expr(expression, dimension=2) == reduced
    assert not expression.canonicalize().is_zero()
    with pytest.raises(ValueError, match="dimension must be positive"):
        expression.canonicalize(dimension=0)


def test_sos_certificate_verify_requires_exact_reconstruction() -> None:
    third = Fraction(1, 3)
    certificate = SosCertificate(["x"], [[0], [1]], [[third, third], [third, third]])
    x = Symbol("x")
    polynomial = third * (x + 1) ** 2

    assert certificate.verify(polynomial=polynomial)
    assert verify_sos_certificate(polynomial, certificate)
    assert not certificate.verify(polynomial + third)
    assert not verify_sos_certificate(polynomial + third, certificate)


def test_sos_certificate_verify_rejects_an_indefinite_gram_form() -> None:
    certificate = SosCertificate(["x"], [[0], [1]], [[0, 1], [1, 1]])

    assert not certificate.verify("x^2 + 2*x")