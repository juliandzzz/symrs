"""Exact compact-SVD derivatives and shape-checked linear matrix operators."""

from fractions import Fraction

import pytest
from symrs import Expr, Matrix
from symrs.ml import matrix_calc, spectral_calculus


def test_large_singular_value_hard_clip_retains_skew_sylvester_factor() -> None:
    u = Matrix(
        [[Fraction(3, 5), Fraction(-4, 5), 0], [Fraction(4, 5), Fraction(3, 5), 0], [0, 0, 1]]
    )
    v = Matrix([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
    coordinates = Matrix([[11, 5, -2], [1, 7, 9], [4, -3, 6]])
    singular_values = [20, 80, 155]
    direction = u @ coordinates @ v.T

    result = spectral_calculus.hard_clip_frechet(u, iter(singular_values), v, direction, 5)
    omega = u.T @ result @ v
    expected = Matrix(
        [
            [0, Fraction(1, 5), Fraction(-6, 35)],
            [Fraction(-1, 5), 0, Fraction(12, 47)],
            [Fraction(6, 35), Fraction(-12, 47), 0],
        ]
    )
    sigma = Matrix.diag(*singular_values)
    assert result == u @ expected @ v.T
    assert -omega == omega.T
    assert sigma @ omega + omega @ sigma == (coordinates - coordinates.T) * 5


@pytest.mark.parametrize("singular_values", [(2, 2), (2, 3)])
def test_cubic_spectral_map_matches_matrix_product_rule(singular_values: tuple[int, int]) -> None:
    basis = Matrix([[Fraction(3, 5), Fraction(-4, 5)], [Fraction(4, 5), Fraction(3, 5)]])
    identity = Matrix.identity(2)
    base = Matrix.diag(*singular_values)
    direction = Matrix([[1, 3], [5, 7]])
    values = [sigma**3 for sigma in singular_values]
    slopes = [3 * sigma**2 for sigma in singular_values]
    expected = direction @ base.T @ base + base @ direction.T @ base + base @ base.T @ direction
    assert (
        spectral_calculus.singular_spectral_frechet(
            identity, singular_values, identity, direction, values, slopes
        )
        == expected
    )
    if singular_values[0] == singular_values[1]:
        assert (
            spectral_calculus.singular_spectral_frechet(
                basis, singular_values, basis, direction, values, slopes
            )
            == expected
        )


def test_hard_clip_crosses_distinct_saturated_and_unsaturated_modes() -> None:
    basis = Matrix.identity(2)
    direction = Matrix([[11, 5], [1, 7]])
    result = spectral_calculus.hard_clip_frechet(basis, [1, 4], basis, direction, 2)
    assert result == Matrix([[11, Fraction(11, 5)], [Fraction(-1, 5), 0]])


def test_hard_clip_handles_rectangular_rank_deficiency_and_rank_zero() -> None:
    u = Matrix([[1], [0]])
    v = Matrix([[1], [0], [0]])
    direction = Matrix([[2, 3, 5], [7, 11, 13]])
    expected = Matrix([[0, Fraction(3, 2), Fraction(5, 2)], [Fraction(7, 2), 11, 13]])
    assert spectral_calculus.hard_clip_frechet(u, [4], v, direction, 2) == expected
    assert spectral_calculus.hard_clip_frechet(u, [1], v, direction, 2) == direction
    assert (
        spectral_calculus.hard_clip_frechet(
            Matrix.zeros(2, 0), [], Matrix.zeros(3, 0), direction, 2
        )
        == direction
    )
    with pytest.raises(ValueError, match="joint null-space"):
        spectral_calculus.singular_spectral_frechet(u, [4], v, direction, [2], [0])


def test_nondifferentiable_and_invalid_spectral_samples_fail_explicitly() -> None:
    identity = Matrix.identity(2)
    direction = Matrix([[1, 3], [5, 7]])
    with pytest.raises(ValueError, match="equals the threshold"):
        spectral_calculus.hard_clip_frechet(identity, [4, 2], identity, direction, 2)
    with pytest.raises(ValueError, match="cannot compare"):
        spectral_calculus.hard_clip_frechet(identity, ["sigma", 4], identity, direction, 2)
    with pytest.raises(ValueError, match="orthonormal columns"):
        spectral_calculus.hard_clip_frechet(identity * 2, [3, 4], identity, direction, 2)
    with pytest.raises(ValueError, match="omit zero modes"):
        spectral_calculus.hard_clip_frechet(identity, [4, 0], identity, direction, 2)
    with pytest.raises(ValueError, match="must agree at repeated singular values"):
        spectral_calculus.singular_spectral_frechet(
            identity, [2, 2], identity, direction, [8, 8], [12, 13]
        )


def test_rectangular_superoperator_composition_sum_and_adjoint() -> None:
    one = matrix_calc.Dimension.one()
    m, n = matrix_calc.Dimension.named("m"), matrix_calc.Dimension.named("n")
    direction_var = matrix_calc.MatrixVar("E", matrix_calc.Shape(m, n))
    seed_var = matrix_calc.MatrixVar("W", matrix_calc.Shape(n, one))
    direction = matrix_calc.MatrixExpr.variable(direction_var)
    seed = matrix_calc.MatrixExpr.variable(seed_var)
    fill = matrix_calc.MatrixExpr.fill
    shape = matrix_calc.Shape
    inner = spectral_calculus.LinearSuperoperator.two_sided(
        fill(shape(one, m), 2), fill(shape(n, m), 3)
    )
    outer = spectral_calculus.LinearSuperoperator.two_sided(
        fill(shape(n, one), 5), fill(shape(m, one), 7)
    )
    composed = outer.compose(inner)
    summed = composed.plus(composed.adjoint().adjoint())
    bindings = matrix_calc.MatrixBindings()
    bindings.define_dimension("m", 2)
    bindings.define_dimension("n", 3)
    bindings.bind(direction_var, [[1, 2, 3], [4, 5, 6]])
    bindings.bind(seed_var, [[-2], [3], [7]])

    assert bindings.evaluate(composed.apply(direction)) == [[Expr(8820)]] * 3
    assert bindings.evaluate(summed.apply(direction)) == [[Expr(17640)]] * 3
    assert bindings.evaluate(composed.adjoint().apply(seed)) == [[Expr(3360)] * 3] * 2
    assert bindings.evaluate(composed.apply(direction).inner(seed)) == [[Expr(70560)]]
    assert bindings.evaluate(direction.inner(composed.adjoint().apply(seed))) == [[Expr(70560)]]
    assert r"	o" in composed._repr_latex_()
    with pytest.raises(ValueError, match="incompatible matrix shapes"):
        composed.apply(seed)
    with pytest.raises(ValueError, match="incompatible matrix shapes"):
        inner.compose(outer)


def test_declared_projector_certifies_rectangular_frobenius_projection() -> None:
    p = matrix_calc.MatrixSymbol("P", 2, 2, projector=True)
    q = matrix_calc.MatrixSymbol("Q", 3, 3, projector=True)
    direction = matrix_calc.MatrixSymbol("E", 2, 3)
    projection = spectral_calculus.LinearSuperoperator.orthogonal_complement_projector(p, q)
    bindings = matrix_calc.MatrixBindings()
    bindings.bind(p, [[1, 0], [0, 0]])
    bindings.bind(q, [[0, 0, 0], [0, 1, 0], [0, 0, 0]])
    bindings.bind(direction, [[1, 2, 3], [4, 5, 6]])

    assert projection.is_certified_orthogonal_projector
    projected = projection.adjoint().apply(direction)
    assert bindings.evaluate(projected) == [[Expr(0)] * 3, [Expr(4), Expr(0), Expr(6)]]
    assert bindings.evaluate(direction.inner(projected)) == [[Expr(52)]]
    assert bindings.evaluate(projected.frobenius_norm_squared()) == [[Expr(52)]]
