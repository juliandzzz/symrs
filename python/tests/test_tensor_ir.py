"""Exact tensor realization, symbolic differentiation and shared ML objectives."""

from __future__ import annotations

from fractions import Fraction

import pytest
from symrs import Expr, ml
from symrs.tensor_ir import (
    ContractionCost,
    DimExpr,
    PrimalCost,
    SvdPart,
    TensorBindings,
    TensorExpr,
)


def test_dimensions_are_shared_with_matrix_calculus() -> None:
    n, m = ml.dims("n m")
    assert isinstance(n, DimExpr)
    assert ml.matrix_calc.Dimension is DimExpr
    assert DimExpr("n") == DimExpr.named("n") == n
    assert (2 * n + m).realize({"n": 3, "m": 5}) == 11
    assert (n * (m + 1)) == n.product(m).plus(n)
    assert n._repr_latex_() == "$n$" and "Dimension" in n._repr_html_()
    with pytest.raises(ValueError, match="positive"):
        TensorExpr.ones([0])
    with pytest.raises(ValueError, match="unbound dimension"):
        n.realize({})


def test_row_major_shape_changes_invalidate_bindings() -> None:
    x = TensorExpr.variable("X", ["m", "n"])
    env = TensorBindings({"m": 2, "n": 3})
    env.bind_matrix(x, [[1, 2, 3], [4, 5, 6]])
    assert env.evaluate(x.transpose()) == [1, 4, 2, 5, 3, 6]
    assert env.matrix(x.permute([1, 0])) == [[1, 4], [2, 5], [3, 6]]
    assert env.evaluate(x.sum(1)) == [6, 15]
    assert env.evaluate(x.reshape([x.axes[0] * x.axes[1]])) == list(range(1, 7))
    assert env.evaluate(TensorExpr.extent("n")) == [3]
    assert "Row-major" in env._repr_html_()
    env.set_size("m", 3)
    env.set_size("n", 2)
    with pytest.raises(ValueError, match="shapes"):
        env.evaluate(x)
    with pytest.raises(ValueError, match="shapes"):
        env.bind(x, [1])
    with pytest.raises(ValueError, match="variable"):
        env.bind(x.transpose(), [0] * 6)


def test_exact_scalar_arithmetic_and_contractions() -> None:
    x = TensorExpr.from_matrix([[1, 2], [3, 4]])
    half = TensorExpr.scalar(Fraction(1, 2))
    values = TensorBindings()
    assert values.evaluate(x.scale(half).add(x.scale(Fraction(1, 2)))) == [1, 2, 3, 4]
    assert values.evaluate(x.hadamard(x).sum_all()) == [30]
    assert values.evaluate(x.trace()) == [5]
    assert TensorExpr.zeros([2, 2]).is_zero()
    assert values.evaluate(x.sub(x)) == [0] * 4
    diag = TensorExpr.einsum([(x, [4, 4])], [4])
    assert values.evaluate(diag) == [1, 4]
    with pytest.raises(ValueError, match="index"):
        TensorExpr.einsum([(x, [4, 5])], [6])
    with pytest.raises(ValueError, match="shapes"):
        x.matmul(TensorExpr.ones([3, 1]))
    with pytest.raises(TypeError, match="rational"):
        x.map(Expr("a"))


def test_factored_jacobians_and_matrix_free_products() -> None:
    x = TensorExpr.variable("x", ["n"])
    v = TensorExpr.ones(x.axes)
    residual = x.hadamard(x) - v
    loss = residual.squared_norm()
    env = TensorBindings({"n": 2})
    env.bind(x, [2, 3])
    assert env.evaluate(loss) == [73]
    assert env.evaluate(loss.gradient(x)) == [24, 96]
    assert env.evaluate(loss.hvp(x, v)) == [44, 104]
    assert env.matrix(loss.hessian(x)) == [[44, 0], [0, 104]]
    assert env.evaluate(residual.jvp(x, v)) == [4, 6]
    assert env.evaluate(residual.vjp(x, v)) == [4, 6]
    assert env.evaluate(residual.gauss_newton_product(x, v)) == [16, 36]
    assert env.unfold(residual.gauss_newton(x), 1) == [[16, 0], [0, 36]]
    assert env.matrix(residual.jacobian(x)) == [[4, 0], [0, 6]]
    work = []
    for schedule in (residual.cross_country, residual.forward_jacobian, residual.reverse_jacobian):
        jacobian, cost = schedule(x, {"n": 2})
        assert env.matrix(jacobian) == [[4, 0], [0, 6]]
        assert isinstance(cost, ContractionCost)
        work.append(cost.work)
        assert "Multiply-adds" in cost._repr_html_() and "W" in cost._repr_latex_()
    assert work[0] == min(work)


def test_matrix_primitives_and_svd_factor_order() -> None:
    x = TensorExpr.variable("X", [2, 2])
    identity = TensorExpr.delta(2)
    env = TensorBindings()
    env.bind(x, [4, 2, 2, 10])
    assert env.evaluate(x.cholesky()) == [2, 0, 1, 3]
    assert env.evaluate(x.solve(identity)) == env.evaluate(x.inverse())
    assert env.evaluate(x @ x.inverse()) == [1, 0, 0, 1]
    assert env.evaluate(x.logdet().gradient(x)) == env.evaluate(x.inverse().transpose())
    env.bind(x, [2, 0, 0, 3])
    reconstructed = TensorExpr.einsum(
        [(x.svd(SvdPart.U), [0, 2]), (x.svd(SvdPart.S), [2]), (x.svd(SvdPart.Vt), [2, 1])],
        [0, 1],
    )
    assert env.evaluate(reconstructed) == [2, 0, 0, 3]
    assert SvdPart.S._repr_latex_() == r"$sigma$"


def test_tensor_display_does_not_expand_shared_graphs() -> None:
    x = TensorExpr.variable("<X>", ["n", 2])
    assert x.variable_name == "<X>" and x.rank == 2
    assert "&lt;X&gt;" in x._repr_html_()
    for _ in range(40):
        x = x + x.map("tanh")
    assert x.node_count() == 81
    assert r"n 	imes 2" in x._repr_latex_()
    assert len(repr(x)) < 100 and "Rank" in x._repr_html_()


def test_batched_attention_has_independent_head_gradients() -> None:
    query = TensorExpr.variable("Q", [2, 1, 1])
    key = TensorExpr.variable("K", [2, 2, 1])
    value = TensorExpr.variable("V", [2, 2, 1])
    env = TensorBindings()
    env.bind(query, [0, 0])
    env.bind(key, [0, 2, 4, -2])
    env.bind(value, [1, 5, 7, 3])
    output = ml.batched_attention(query, key, value)
    assert env.evaluate(output) == [3, 5]
    assert env.evaluate(output.sum_all().gradient(query)) == [2, 6]
    with pytest.raises(ValueError, match="shapes"):
        ml.batched_attention(query, key, TensorExpr.zeros([1, 2, 1]))


def test_weighted_class_loss_and_residual_layer() -> None:
    logits = TensorExpr.variable("L", [2, 2])
    env = TensorBindings()
    env.bind(logits, [0] * 4)
    targets = TensorExpr.from_matrix([[4, 0], [0, 0]])
    loss = ml.categorical_cross_entropy(logits, targets, class_axis=0)
    assert env.evaluate(logits.softmax(0)) == [Fraction(1, 2)] * 4
    assert env.evaluate(loss.gradient(logits)) == [-2, 0, 2, 0]
    x = TensorExpr.from_matrix([[2, 3], [4, 2]])
    up = TensorExpr.variable("U", [2, 1])
    env.bind(up, [1, -1])
    residual = ml.residual_mlp(x, up, TensorExpr.from_matrix([[5, 7]]), activation=2)
    assert env.evaluate(residual) == [7, 10, 24, 30]
    assert env.evaluate(residual.sum_all().gradient(up)) == [144, 24]


def test_primal_cost_matches_symbolic_and_realized_contraction_work() -> None:
    d = DimExpr.named("d")
    c = TensorExpr.variable("C", [d, d, d, d])
    c4 = TensorExpr.einsum(
        [(c, [0, 1, 2, 3]), (c, [2, 3, 4, 5]), (c, [4, 5, 6, 7]), (c, [6, 7, 0, 1])], []
    )
    cost = c4.primal_cost()
    assert isinstance(cost, PrimalCost)
    assert cost.flops is not None
    assert cost.realize({"d": 4}) == (16896, 513)
    assert "FLOPs" in cost._repr_html_() and "FLOPs" in cost._repr_latex_()
