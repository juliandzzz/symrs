"""Dimension-free matrix algebra, calculus, and exact block realization."""

from fractions import Fraction

import pytest
import symrs as sr
from symrs.ml import matrix_calc as mc


def test_stiefel_quadratic_reduces_to_linear_with_relations() -> None:
    m, n = sr.dims("m n")
    s = sr.MatrixSymbol("S", m, m, psd=True)
    z, z_star, m_hat = (sr.MatrixSymbol(name, m, n) for name in ("Z", "Z_star", "M_hat"))
    identity = sr.MatrixExpr.identity(m)
    relations = [
        (z @ z.T).relation(identity),
        sr.MatrixRelation(z_star @ z_star.T, identity),
        (s @ z_star).relation(-m_hat),
    ]
    delta = z - z_star
    f = Fraction(1, 2) * ((s ** Fraction(1, 2)) @ delta).frobenius_norm_squared()
    assert f.equivalent(m_hat.inner(delta), relations)
    assert (
        (f - m_hat.inner(delta))
        .simplify(relations)
        .equivalent(sr.MatrixExpr.fill(mc.Shape.scalar(), 0))
    )
    assert not (z.T @ z).equivalent(sr.MatrixExpr.identity(n), relations)
    assert "=" in relations[0]._repr_latex_()


def test_block_shape_realization_and_exact_power_derivatives() -> None:
    m, n = sr.dims("m n")
    x = sr.MatrixSymbol("X", m, n)
    diagonal = [sr.MatrixExpr.fill(mc.Shape.square(d), 0) for d in (m, n)]
    b = sr.BlockMatrix([[diagonal[0], x], [x.T, diagonal[1]]])
    assert b.shape == mc.Shape.square(m + n)
    assert "bmatrix" in b._repr_latex_()
    bindings = mc.MatrixBindings()
    bindings.define_dimension("m", 2)
    bindings.define_dimension("n", 1)
    bindings.bind(x, [[3], [4]])
    assert bindings.evaluate(b) == [[0, 0, 3], [0, 0, 4], [3, 4, 0]]
    a = sr.MatrixSymbol("A", m, m, spd=True)
    h = sr.MatrixSymbol("H", m, m, symmetric=True)
    bindings.bind(a, [[4, 0], [0, 9]])
    bindings.bind(h, [[0, 2], [2, 0]])
    first = sr.D(a ** Fraction(1, 2), a, h)
    second = sr.D(first, a, h)
    assert bindings.evaluate(first) == [[0, Fraction(2, 5)], [Fraction(2, 5), 0]]
    assert bindings.evaluate(second) == [[Fraction(-2, 25), 0], [0, Fraction(-4, 75)]]
    bindings.bind(a, [[1, 0], [0, -1]])
    with pytest.raises(ValueError):
        bindings.evaluate(first)


def test_block_matrix_product_expansion_in_equivalent() -> None:
    m, n = sr.dims("m n")
    x = sr.MatrixSymbol("X", m, n)
    a = sr.MatrixSymbol("A", m, m, spd=True)
    b = sr.BlockMatrix([[x, a]])
    assert (b @ b.T).equivalent(x @ x.T + a @ a.T)
    assert (b @ b.T).equivalent(x @ x.T + a**2)
