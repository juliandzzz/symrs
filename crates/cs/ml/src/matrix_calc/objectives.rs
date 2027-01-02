//! Neural network layers and losses over the shared dimension-free tensor DAG.

use num_rational::BigRational;
use symrs::math::structures::tensor_ir::{IndexId, Result, TensorError, TensorExpr, Unary};

/// Scaled dot-product attention, independently over every leading batch or head axis.
/// For `Q[..., q, d]`, `K[..., k, d]` and `V[..., k, v]`, return `Y[..., q, v]`.
/// All leading axes must match exactly; no implicit broadcasting takes place.
pub fn batched_attention(
    query: &TensorExpr,
    key: &TensorExpr,
    value: &TensorExpr,
) -> Result<TensorExpr> {
    let [batch @ .., _, width] = query.axes() else {
        return Err(TensorError::Shape);
    };
    let [q, k, feature] = [batch.len(), query.rank() - 1, query.rank()].map(IndexId);
    let indices = |row, col| {
        (0..batch.len())
            .map(IndexId)
            .chain([row, col])
            .collect::<Vec<_>>()
    };
    let dots = TensorExpr::einsum(
        vec![
            (query.clone(), indices(q, feature)),
            (key.clone(), indices(k, feature)),
        ],
        &indices(q, k),
    )?;
    let scale =
        TensorExpr::extent(width.clone()).map(Unary::Pow(BigRational::new((-1).into(), 2.into())));
    let weights = dots.scale(&scale)?.softmax(query.rank() - 1)?;
    TensorExpr::einsum(
        vec![
            (weights, indices(q, k)),
            (value.clone(), indices(k, feature)),
        ],
        &indices(q, feature),
    )
}

/// Sum `-targets · log(softmax(logits))` along the class axis and over examples.
/// The log-partition term is weighted by the target mass, so this also handles
/// unnormalized soft labels and zero-weight examples without extra assumptions.
pub fn categorical_cross_entropy(
    logits: &TensorExpr,
    targets: &TensorExpr,
    class_axis: usize,
) -> Result<TensorExpr> {
    let score = logits.hadamard(targets)?.sum_all()?;
    let log_partition = logits.map(Unary::Exp).sum(class_axis)?.map(Unary::Log);
    let mass = targets.sum(class_axis)?;
    log_partition.hadamard(&mass)?.sum_all()?.sub(&score)
}

/// Apply `x + activation(x W_up) W_down` over the final feature axis.
/// The two weight matrices are shared by all examples and sequence positions.
pub fn residual_mlp(
    input: &TensorExpr,
    up: &TensorExpr,
    down: &TensorExpr,
    activation: Unary,
) -> Result<TensorExpr> {
    let Some(last) = input.rank().checked_sub(1) else {
        return Err(TensorError::Shape);
    };
    let feature = IndexId(last);
    let hidden = IndexId(input.rank());
    let axes = (0..input.rank()).map(IndexId).collect::<Vec<_>>();
    let mut expanded = axes.clone();
    expanded[last] = hidden;
    let projected = TensorExpr::einsum(
        vec![
            (input.clone(), axes.clone()),
            (up.clone(), vec![feature, hidden]),
        ],
        &expanded,
    )?;
    let update = TensorExpr::einsum(
        vec![
            (projected.map(activation), expanded),
            (down.clone(), vec![hidden, feature]),
        ],
        &axes,
    )?;
    input.add(&update)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::BTreeMap, num::NonZeroUsize};
    use symrs::{
        Expr,
        math::structures::tensor_ir::{DimExpr, TensorBindings},
    };

    #[test]
    fn attention_has_independent_heads_and_query_derivatives() -> Result<()> {
        let query = variable("Q", [2, 1, 1]);
        let key = variable("K", [2, 2, 1]);
        let value = variable("V", [2, 2, 1]);
        let mut env = TensorBindings::default();
        env.bind(&query, ints([0, 0]))?;
        env.bind(&key, ints([0, 2, 4, -2]))?;
        env.bind(&value, ints([1, 5, 7, 3]))?;
        let output = batched_attention(&query, &key, &value)?;
        assert_eq!(env.evaluate(&output)?, ints([3, 5]));
        // At zero logits each head contributes (k₀-k₁)(v₀-v₁)/4.
        assert_eq!(
            env.evaluate(&output.sum_all()?.gradient(&query)?)?,
            ints([2, 6])
        );
        assert!(batched_attention(&query, &key, &variable("V", [1, 2, 1])).is_err());
        Ok(())
    }

    #[test]
    fn weighted_class_loss_hessian_has_no_cross_example_terms() -> Result<()> {
        let logits = variable("L", [2, 2]);
        let targets = variable("T", [2, 2]);
        let mut env = TensorBindings::default();
        env.bind(&logits, ints([0, 0, 0, 0]))?;
        env.bind(&targets, ints([4, 0, 0, 0]))?;
        let loss = categorical_cross_entropy(&logits, &targets, 0)?;
        assert_eq!(env.evaluate(&loss.gradient(&logits)?)?, ints([-2, 0, 2, 0]));
        let hessian = loss.hessian(&logits)?;
        assert_eq!(
            env.evaluate(&hessian)?,
            ints([1, 0, -1, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0])
        );
        Ok(())
    }

    #[test]
    fn residual_mlp_shares_weights_but_not_activations() -> Result<()> {
        let x = variable("X", [1, 2, 2]);
        let up = variable("U", [2, 1]);
        let down = variable("D", [1, 2]);
        let mut env = TensorBindings::default();
        env.bind(&x, ints([2, 3, 4, 2]))?;
        env.bind(&up, ints([1, -1]))?;
        env.bind(&down, ints([5, 7]))?;
        let square = Unary::Pow(BigRational::from_integer(2.into()));
        let residual = residual_mlp(&x, &up, &down, square)?;
        assert_eq!(env.evaluate(&residual)?, ints([7, 10, 24, 30]));
        let loss = residual.sum_all()?;
        assert_eq!(env.evaluate(&loss.gradient(&up)?)?, ints([144, 24]));
        // The skip is independent of U, leaving the Hessian of 12 ‖X U‖².
        assert_eq!(
            env.evaluate(&loss.hessian(&up)?)?,
            ints([480, 336, 336, 312])
        );
        Ok(())
    }

    #[test]
    fn full_gradient_and_hessian_graphs_do_not_grow_with_parameter_count() -> Result<()> {
        let profile = |tokens, width, hidden| -> Result<_> {
            let x = variable("X", [tokens, width]);
            let up = variable("U", [width, hidden]);
            let down = variable("D", [hidden, width]);
            let targets = variable("T", [tokens, width]);
            let logits = residual_mlp(&x, &up, &down, Unary::Tanh)?;
            let loss = categorical_cross_entropy(&logits, &targets, 1)?;
            let gradient = loss.gradient(&up)?;
            let hessian = loss.hessian(&up)?;
            assert_eq!(gradient.axes(), up.axes());
            assert_eq!(hessian.axes(), [up.axes(), up.axes()].concat());
            Ok((gradient.node_count(), hessian.node_count()))
        };
        let small = profile(16, 16, 64)?;
        assert_eq!(small, profile(512, 512, 2048)?);
        // 67,108,864 parameters and 2^52 Hessian entries, without realizing either.
        assert_eq!(small, profile(4096, 4096, 16384)?);
        Ok(())
    }

    #[test]
    fn bottleneck_network_beats_both_one_sided_jacobian_schedules() -> Result<()> {
        let [width, hidden, bottleneck] = ["d", "h", "k"].map(DimExpr::named);
        let x = TensorExpr::variable("X", vec![dim(1), width.clone()]);
        let a = TensorExpr::variable("A", vec![width.clone(), hidden.clone()]);
        let b = TensorExpr::variable("B", vec![hidden, bottleneck.clone()]);
        let c = TensorExpr::variable("C", vec![bottleneck, width]);
        let mut output = x.map(Unary::Tanh);
        for weight in [&a, &b, &c] {
            output = output.matmul(weight)?.map(Unary::Tanh);
        }
        let sizes = BTreeMap::from(
            [("d", 4096), ("h", 64), ("k", 16)]
                .map(|(name, n)| (name.to_owned(), NonZeroUsize::new(n).unwrap())),
        );
        let (jf, forward) = output.forward_jacobian(&x, &sizes)?;
        let (jr, reverse) = output.reverse_jacobian(&x, &sizes)?;
        let (jacobian, mixed) = output.cross_country(&x, &sizes)?;
        assert_eq!(jacobian.axes(), [output.axes(), x.axes()].concat());
        assert_eq!(
            (forward.work, reverse.work),
            (70_083_674_112, 70_083_674_112)
        );
        assert_eq!(mixed.work, 2_437_939_200);
        assert!(mixed.forward_steps > 0 && mixed.reverse_steps > 0);

        // Reuse the same symbolic plans at small extents. At X = 0, J = (A B C)ᵀ.
        let mut env = TensorBindings::default();
        for (name, n) in [("d", 2), ("h", 2), ("k", 1)] {
            env.set_size(name, NonZeroUsize::new(n).unwrap());
        }
        env.bind(&x, ints([0, 0]))?;
        env.bind(&a, ints([1, 2, -1, 3]))?;
        env.bind(&b, ints([3, 2]))?;
        env.bind(&c, ints([1, -2]))?;
        for plan in [jf, jr, jacobian] {
            assert_eq!(env.evaluate(&plan)?, ints([7, 3, -14, -6]));
        }
        Ok(())
    }

    fn dim(n: usize) -> DimExpr {
        DimExpr::known(NonZeroUsize::new(n).unwrap())
    }

    fn variable<const N: usize>(name: &str, axes: [usize; N]) -> TensorExpr {
        TensorExpr::variable(name, axes.map(dim).to_vec())
    }

    fn ints<const N: usize>(entries: [i64; N]) -> Vec<Expr> {
        entries.map(Expr::integer).to_vec()
    }
}
