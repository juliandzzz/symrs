//! Exact attention, low-rank adaptation, curvature products and rotary scores.

use num_rational::BigRational;
use symrs::{Expr, SymbolicExprMatrix, cos, sin};

use super::{Dimension, MatrixCalcError, MatrixExpr, MatrixVar, ScalarMap, Shape};

/// Unmasked, single-head scaled dot-product attention for real inputs.
///
/// For query rows `Q`, key rows `K` and value rows `V`, returns
/// `softmax_rows(Q Kᵀ / √d) V`, where `d` is the positive common query/key
/// width. Named extents are resolved when the expression is evaluated.
/// Fréchet derivatives and pullbacks use the same expression DAG as the forward pass.
///
/// # Errors
///
/// Returns [`MatrixCalcError::ShapeMismatch`] if the query and key widths or
/// the key and value row counts do not match.
pub fn scaled_dot_product_attention(
    query: &MatrixExpr,
    key: &MatrixExpr,
    value: &MatrixExpr,
) -> Result<MatrixExpr, MatrixCalcError> {
    let dots = query.matmul(&key.transpose())?;
    let scale = MatrixExpr::extent(query.shape().cols.clone())
        .map(ScalarMap::Power(BigRational::new((-1).into(), 2.into())));
    scale.kronecker(&dots).softmax().matmul(value)
}

/// Effective LoRA weight `W + scale · B A` in output-by-input layout.
///
/// `B` has shape output-by-rank and `A` has shape rank-by-input. The caller
/// supplies the fixed scalar (typically `α/r`). The rank of the update is at
/// most `r`; no rank or invertibility assumption is needed to differentiate.
/// Differentiate with respect to the factor variables using the generic AD API;
/// keep the base weight fixed by not differentiating with respect to it.
///
/// # Errors
///
/// Returns [`MatrixCalcError::ShapeMismatch`] if the factor product or its
/// addition to the base weight has incompatible shapes.
pub fn lora_weight(
    base: &MatrixExpr,
    left_factor: &MatrixExpr,
    right_factor: &MatrixExpr,
    scale: Expr,
) -> Result<MatrixExpr, MatrixCalcError> {
    base.plus(&left_factor.matmul(right_factor)?.scale(scale))
}

/// Matrix-free curvature pullback `J* H J [direction]` with Frobenius adjoint `J*`.
///
/// `J` is the Fréchet derivative of `output` with respect to `parameter`.
/// `output_action` supplies the linear action of `H` on an output-shaped
/// tangent at the current point. An output-space loss Hessian gives generalized
/// Gauss–Newton curvature; an output-space Fisher metric gives Fisher curvature.
/// The result is not the full loss Hessian in general: it omits the term from
/// second derivatives of `output`. If `H` is positive semidefinite, so is
/// the pulled-back operator. No Jacobian or parameter-space matrix is formed.
///
/// # Errors
///
/// Propagates errors from `output_action`; returns [`MatrixCalcError::ShapeMismatch`]
/// if the direction has the wrong parameter shape or the action changes output shape.
pub fn pullback_curvature(
    output: &MatrixExpr,
    parameter: &MatrixVar,
    direction: &MatrixExpr,
    output_action: impl FnOnce(&MatrixExpr) -> Result<MatrixExpr, MatrixCalcError>,
) -> Result<MatrixExpr, MatrixCalcError> {
    let pushed = output.frechet(parameter, direction)?;
    output.pullback(parameter, &output_action(&pushed)?)
}

/// Exact Fisher product for independent categorical draws from rows of real logits.
///
/// Each logit row with probability vector `p = softmax(logits_row)` has
/// output-space Fisher `diag(p) - p pᵀ`, the expected score outer product
/// under the model. The action is applied by rowwise inner products, without
/// forming that matrix. Independent rows contribute a sum, not a batch mean.
/// This is also the GGN product for summed categorical cross-entropy, not the
/// empirical Fisher of fixed observed labels.
///
/// # Errors
///
/// Returns [`MatrixCalcError::ShapeMismatch`] if the direction has the wrong
/// parameter shape.
pub fn categorical_fisher_vector_product(
    logits: &MatrixExpr,
    parameter: &MatrixVar,
    direction: &MatrixExpr,
) -> Result<MatrixExpr, MatrixCalcError> {
    let probabilities = logits.softmax();
    let ones = MatrixExpr::fill(
        Shape::new(logits.shape().cols.clone(), Dimension::one()),
        Expr::integer(1),
    );
    pullback_curvature(logits, parameter, direction, |tangent| {
        let weighted = probabilities.hadamard(tangent)?;
        let mean = weighted.matmul(&ones)?.matmul(&ones.transpose())?;
        weighted.plus(&probabilities.hadamard(&mean)?.scale(Expr::integer(-1)))
    })
}

/// K-FAC block for a real affine layer `z = W a`: `E[a aᵀ] ⊗ E[g gᵀ]`.
///
/// Rows of `activations` and `scores` are matched samples of the input `a`
/// and preactivation score `g`. Each expectation is the uncentered sample
/// mean with divisor equal to the positive row count. The Kronecker order
/// matches column-major `vec(W)` for output-by-input `W`, since
/// `vec(g aᵀ) = a ⊗ g`. This replaces the joint moment of `a ⊗ g` by a
/// product of moments; it is not generally the exact Fisher block.
///
/// # Errors
///
/// Returns [`MatrixCalcError::ShapeMismatch`] if the row extents do not match.
pub fn kfac_block(
    activations: &MatrixExpr,
    scores: &MatrixExpr,
) -> Result<MatrixExpr, MatrixCalcError> {
    let samples = &activations.shape().rows;
    if &scores.shape().rows != samples {
        return Err(MatrixCalcError::ShapeMismatch);
    }
    let reciprocal = MatrixExpr::extent(samples.clone())
        .map(ScalarMap::Power(BigRational::from_integer((-1).into())));
    let a_moment = reciprocal.kronecker(&activations.transpose().matmul(activations)?);
    let g_moment = reciprocal.kronecker(&scores.transpose().matmul(scores)?);
    Ok(a_moment.kronecker(&g_moment))
}

/// Sparse block-diagonal rotary matrix for a nonempty sequence of real angles.
///
/// Angle `θᵢ` rotates adjacent column-vector coordinates `(2i, 2i+1)`
/// by the block `[[cos θᵢ, -sin θᵢ], [sin θᵢ, cos θᵢ]]`.
///
/// # Errors
///
/// Returns [`MatrixCalcError::ShapeMismatch`] for no angles,
/// [`MatrixCalcError::DimensionOverflow`] if the rotation extent overflows, or
/// an underlying symbolic matrix construction error.
pub fn rope_rotation(angles: &[Expr]) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    if angles.is_empty() {
        return Err(MatrixCalcError::ShapeMismatch);
    }
    let size = angles
        .len()
        .checked_mul(2)
        .ok_or(MatrixCalcError::DimensionOverflow)?;
    let entries = angles.iter().enumerate().flat_map(|(i, angle)| {
        let row = 2 * i;
        let (c, s) = (cos(angle), sin(angle));
        [
            (row, row, c.clone()),
            (row, row + 1, -s.clone()),
            (row + 1, row, s),
            (row + 1, row + 1, c),
        ]
    });
    Ok(SymbolicExprMatrix::from_triplets(size, size, entries)?)
}

/// Exact inner product of independently rotated real query and key vectors.
///
/// Uses `⟨R(φ) q, R(ψ) k⟩ = qᵀ R(ψ − φ) k` for adjacent-coordinate
/// blocks: `R(φ)ᵀ R(ψ) = R(ψ − φ)` by the angle-addition identities.
/// For `φᵢ = m ωᵢ` and `ψᵢ = n ωᵢ` with common per-block frequencies,
/// the positional dependence is only through the relative offset `n − m`.
///
/// # Errors
///
/// Returns [`MatrixCalcError::ShapeMismatch`] unless both vectors have the
/// same positive even length and each angle slice has one angle per pair.
pub fn rope_relative_score(
    query: &[Expr],
    key: &[Expr],
    query_angles: &[Expr],
    key_angles: &[Expr],
) -> Result<Expr, MatrixCalcError> {
    let (query_pairs, query_tail) = query.as_chunks::<2>();
    let (key_pairs, key_tail) = key.as_chunks::<2>();
    if query_pairs.is_empty()
        || query_pairs.len() != key_pairs.len()
        || !query_tail.is_empty()
        || !key_tail.is_empty()
        || query_angles.len() != query_pairs.len()
        || key_angles.len() != query_angles.len()
    {
        return Err(MatrixCalcError::ShapeMismatch);
    }
    Ok(Expr::add(
        query_pairs
            .iter()
            .zip(key_pairs)
            .zip(query_angles.iter().zip(key_angles))
            .map(|(([q0, q1], [k0, k1]), (phi, psi))| {
                let relative = psi.clone() - phi.clone();
                let dot = q0.clone() * k0.clone() + q1.clone() * k1.clone();
                let cross = q1.clone() * k0.clone() - q0.clone() * k1.clone();
                dot * cos(&relative) + cross * sin(relative)
            }),
    ))
}

#[cfg(test)]
#[path = "network_tests.rs"]
mod tests;
