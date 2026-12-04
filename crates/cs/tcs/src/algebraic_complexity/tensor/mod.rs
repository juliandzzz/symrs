//! Exact Brent-equation verification for matrix multiplication over the rationals.

use num_rational::BigRational;
use num_traits::{One, Zero};
use rayon::prelude::*;

use crate::{TcsError, TcsLimits};

/// Dimensions of an `(rows × inner)` by `(inner × cols)` product.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatrixMultiplicationShape {
    /// Rows of the left factor and output.
    pub rows: usize,
    /// Columns of the left factor and rows of the right factor.
    pub inner: usize,
    /// Columns of the right factor and output.
    pub cols: usize,
}

/// One term of a bilinear algorithm: `left(A) * right(B) * output`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FactorTriple {
    factors: [Vec<BigRational>; 3],
}

impl FactorTriple {
    /// Stores three row-major factors. [`verify_brent`] checks their lengths and coefficients.
    pub fn new(left: Vec<BigRational>, right: Vec<BigRational>, output: Vec<BigRational>) -> Self {
        Self {
            factors: [left, right, output],
        }
    }

    /// Borrows the row-major factors in left, right, output order.
    #[must_use]
    pub fn factors(&self) -> [&[BigRational]; 3] {
        self.factors.each_ref().map(Vec::as_slice)
    }
}

/// A nonzero difference between a submitted coefficient and its Brent-equation target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrentResidual {
    /// Zero-based `[row, column]` of the left input entry.
    pub left: [usize; 2],
    /// Zero-based `[row, column]` of the right input entry.
    pub right: [usize; 2],
    /// Zero-based `[row, column]` of the output entry.
    pub output: [usize; 2],
    /// Submitted coefficient minus the target (one if the matrix indices match, else zero).
    pub difference: BigRational,
}

/// Checks every coefficient of a candidate matrix multiplication algorithm.
///
/// Returns all nonzero residuals in lexicographic `(left, right, output)` order. An empty
/// residual list proves a rank upper bound of `terms.len()`, not its optimality.
/// For `A[i,j] * B[k,l]` contributing to `C[p,q]`, the target is one exactly when
/// `i == p`, `j == k`, and `l == q`. No output transposition is used.
/// Each factor has one coefficient per entry of its corresponding matrix, in row-major order.
///
/// # Errors
/// Returns [`TcsError::InvalidInput`] for zero dimensions, wrong factor lengths or zero
/// denominators, and [`TcsError::LimitExceeded`] when the extents or work exceed `limits`.
/// The matrix budget bounds both the number of submitted factor entries and the number
/// of possible residuals. Work counts each input entry, tensor coefficient, and term probe;
/// it does not bound the bit complexity of arithmetic on the supplied rational numbers.
pub fn verify_brent(
    shape: MatrixMultiplicationShape,
    terms: &[FactorTriple],
    limits: &TcsLimits,
) -> Result<Vec<BrentResidual>, TcsError> {
    let lengths = factor_lengths(shape)?;
    let (extent, work) = check_verification_limits(lengths, terms.len(), limits)?;
    validate_factors(terms, lengths)?;

    let [_, right_len, output_len] = lengths;
    let residual = |offset: usize| {
        let pair = offset / output_len;
        coefficient_residual(
            shape,
            terms,
            [pair / right_len, pair % right_len, offset % output_len],
        )
    };
    const PARALLEL_WORK: usize = 1 << 16;
    if work >= PARALLEL_WORK {
        Ok((0..extent).into_par_iter().filter_map(residual).collect())
    } else {
        Ok((0..extent).filter_map(residual).collect())
    }
}

/// Strassen’s seven terms for a `2 × 2` matrix product, in row-major factor order.
#[must_use]
pub fn strassen_2x2() -> [FactorTriple; 7] {
    [
        [[1, 0, 0, 1], [1, 0, 0, 1], [1, 0, 0, 1]],
        [[0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 1, -1]],
        [[1, 0, 0, 0], [0, 1, 0, -1], [0, 1, 0, 1]],
        [[0, 0, 0, 1], [-1, 0, 1, 0], [1, 0, 1, 0]],
        [[1, 1, 0, 0], [0, 0, 0, 1], [-1, 1, 0, 0]],
        [[-1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 1]],
        [[0, 1, 0, -1], [0, 0, 1, 1], [1, 0, 0, 0]],
    ]
    .map(|term| FactorTriple {
        factors: term.map(|factor| {
            factor
                .into_iter()
                .map(|value| BigRational::from_integer(value.into()))
                .collect()
        }),
    })
}

/// The 49 terms for a `4 × 4` product obtained by applying Strassen to `2 × 2` blocks
/// and to each block product. Factors index actual matrix entries in row-major order.
#[must_use]
pub fn strassen_4x4() -> [FactorTriple; 49] {
    let base = strassen_2x2();
    std::array::from_fn(|pair| {
        let outer = base[pair / base.len()].factors();
        let inner = base[pair % base.len()].factors();
        FactorTriple {
            factors: std::array::from_fn(|axis| block_factor(outer[axis], inner[axis])),
        }
    })
}

fn factor_lengths(shape: MatrixMultiplicationShape) -> Result<[usize; 3], TcsError> {
    let MatrixMultiplicationShape { rows, inner, cols } = shape;
    if [rows, inner, cols].contains(&0) {
        return Err(TcsError::InvalidInput(
            "matrix multiplication dimensions must be positive",
        ));
    }
    match [
        rows.checked_mul(inner),
        inner.checked_mul(cols),
        rows.checked_mul(cols),
    ] {
        [Some(left), Some(right), Some(output)] => Ok([left, right, output]),
        _ => Err(TcsError::LimitExceeded("Brent factor dimensions")),
    }
}

fn check_verification_limits(
    [left, right, output]: [usize; 3],
    terms: usize,
    limits: &TcsLimits,
) -> Result<(usize, usize), TcsError> {
    let pair_count = left
        .checked_mul(right)
        .ok_or(TcsError::LimitExceeded("Brent coefficient extent"))?;
    let factor_width = left
        .checked_add(right)
        .and_then(|width| width.checked_add(output))
        .ok_or(TcsError::LimitExceeded("Brent factor dimensions"))?;
    limits.require_states(terms)?;
    limits.require_matrix(terms, factor_width)?;
    limits.require_matrix(pair_count, output)?;
    let extent = pair_count * output;
    let factor_entries = terms * factor_width;
    let work = extent
        .checked_mul(terms)
        .and_then(|probes| probes.checked_add(extent))
        .and_then(|probes| probes.checked_add(factor_entries))
        .ok_or(TcsError::LimitExceeded("Brent verification work"))?;
    limits.require_work(work)?;
    Ok((extent, work))
}

fn validate_factors(terms: &[FactorTriple], lengths: [usize; 3]) -> Result<(), TcsError> {
    for term in terms {
        for (factor, expected) in term.factors().into_iter().zip(lengths) {
            if factor.len() != expected {
                return Err(TcsError::InvalidInput("Brent factor has the wrong length"));
            }
            if factor.iter().any(|entry| entry.denom().is_zero()) {
                return Err(TcsError::InvalidInput(
                    "Brent factor contains a zero denominator",
                ));
            }
        }
    }
    Ok(())
}

fn coefficient_residual(
    shape: MatrixMultiplicationShape,
    terms: &[FactorTriple],
    [a, b, c]: [usize; 3],
) -> Option<BrentResidual> {
    let left = [a / shape.inner, a % shape.inner];
    let right = [b / shape.cols, b % shape.cols];
    let output = [c / shape.cols, c % shape.cols];
    let mut difference = BigRational::zero();
    for term in terms {
        let [left_factor, right_factor, out_factor] = term.factors();
        let (u, v, w) = (&left_factor[a], &right_factor[b], &out_factor[c]);
        if !u.is_zero() && !v.is_zero() && !w.is_zero() {
            difference += u * v * w;
        }
    }
    if left[1] == right[0] && output == [left[0], right[1]] {
        difference -= BigRational::one();
    }
    (!difference.is_zero()).then_some(BrentResidual {
        left,
        right,
        output,
        difference,
    })
}

fn block_factor(outer: &[BigRational], inner: &[BigRational]) -> Vec<BigRational> {
    (0..16)
        .map(|index| {
            let (row, col) = (index / 4, index % 4);
            &outer[2 * (row / 2) + col / 2] * &inner[2 * (row % 2) + col % 2]
        })
        .collect()
}

#[cfg(test)]
mod tests;
