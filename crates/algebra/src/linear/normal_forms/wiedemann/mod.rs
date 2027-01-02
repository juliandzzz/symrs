//! Block Wiedemann over a prime field with an opaque matrix-vector product.

use crate::Zp64;
use crate::linear::exact_field::FieldError;
use crate::linear::{DenseMatrix, MatrixField};
use crate::modular::ff_kernel::splitmix64;
use symrs_core::{Cancelled, check_cancelled};

mod generator;
pub use generator::minimal_matrix_generator;

/// Try a single deterministic block projection to solve `A x = rhs` over `field`.
/// `apply(x, y)` must overwrite `y` with canonical residues of `A x`. Both
/// slices have length `rhs.len()`. No transposed product is needed.
/// The effective width `b` is the smaller of `block_size` and the dimension
/// `n`. We use `2 ceil(n/b)` projected blocks: the generic degree bound, not
/// a guarantee that a given finite-field projection captures every direction.
/// Storage is `O(n b)` and the matrix-free work is `O(n)` applications plus
/// `O(n² b)` field operations for dense projections and matrix recurrences.
///
/// Every `Some(x)` passes an independent product check against the original
/// system. This does not certify uniqueness. `None` means an unlucky projection,
/// an unsuitable system, a zero block size or insufficient workspace, not a
/// proof of inconsistency. Retry with another seed or use an exact fallback.
pub fn block_wiedemann_solve(
    field: Zp64,
    rhs: &[u64],
    block_size: usize,
    seed: u64,
    apply: impl Fn(&[u64], &mut [u64]),
) -> Result<Option<Vec<u64>>, Cancelled> {
    check_cancelled()?;
    if block_size == 0 {
        return Ok(None);
    }
    let n = rhs.len();
    let (Some(mut x), Some(mut scratch)) = (zeroes(n), zeroes(n)) else {
        return Ok(None);
    };
    if rhs.iter().any(|&v| field.normalize(v) != 0) {
        let Some(projection) = Projection::new(field, rhs, block_size.min(n), seed, &apply) else {
            return Ok(None);
        };
        let Some(sequence) = projection.moments(field, &mut x, &mut scratch, &apply)? else {
            return Ok(None);
        };
        let Some(generator) = minimal_matrix_generator(field, &sequence)? else {
            return Ok(None);
        };
        let Some(weights) = inverse_column(field, &generator[0])? else {
            return Ok(None);
        };
        x.fill(0);
        projection.evaluate(
            field,
            &generator[1..],
            weights.as_slice(),
            &mut x,
            &mut scratch,
            &apply,
        )?;
    }
    check_cancelled()?;
    apply(&x, &mut scratch);
    check_cancelled()?;
    let verified = scratch
        .iter()
        .zip(rhs)
        .all(|(&v, &target)| v == field.normalize(target));
    Ok(verified.then_some(x))
}

// Both blocks are column-major, so the operator and dot products work on
// contiguous vectors. No Krylov vectors from preceding powers are retained.
struct Projection {
    left: Vec<u64>,
    right: Vec<u64>,
    shift: Vec<u64>,
}

impl Projection {
    fn new(
        field: Zp64,
        rhs: &[u64],
        width: usize,
        mut seed: u64,
        apply: &impl Fn(&[u64], &mut [u64]),
    ) -> Option<Self> {
        let n = rhs.len();
        let cells = n.checked_mul(width)?;
        let mut left = zeroes(cells)?;
        let mut right = zeroes(cells)?;
        let mut shift = zeroes(n)?;
        for v in left.iter_mut().chain(&mut right[n..]).chain(&mut shift) {
            *v = field.normalize(splitmix64(&mut seed));
        }
        // Even a fixed eigenvector RHS should not force an unbalanced Krylov
        // profile. With invertible A, b + A r randomizes the first column too.
        apply(&shift, &mut right[..n]);
        for (v, &target) in right[..n].iter_mut().zip(rhs) {
            *v = field.add(*v, field.normalize(target));
        }
        Some(Self { left, right, shift })
    }

    // Horizontal concatenation of Uᵀ A^k V, k = 0, …, 2 ceil(n/b) - 1.
    fn moments(
        &self,
        field: Zp64,
        current: &mut Vec<u64>,
        next: &mut Vec<u64>,
        apply: &impl Fn(&[u64], &mut [u64]),
    ) -> Result<Option<DenseMatrix<u64>>, Cancelled> {
        let n = current.len();
        let b = self.left.len() / n;
        let Some(stride) = n
            .div_ceil(b)
            .checked_mul(b)
            .and_then(|padded| padded.checked_mul(2))
        else {
            return Ok(None);
        };
        let Some(mut data) = stride.checked_mul(b).and_then(zeroes) else {
            return Ok(None);
        };
        for (j, v) in self.right.chunks_exact(n).enumerate() {
            current.copy_from_slice(v);
            for pos in (j..stride).step_by(b) {
                check_cancelled()?;
                if pos != j {
                    apply(current, next);
                    std::mem::swap(current, next);
                }
                for (row, u) in data.chunks_exact_mut(stride).zip(self.left.chunks_exact(n)) {
                    row[pos] = field.dot_product_mod(u, current);
                }
            }
        }
        Ok(DenseMatrix::new(b, stride, data).ok())
    }

    // If ∑ A^i V Fᵢ = 0 and F₀ w = e₀, then
    // A⁻¹ b = -r - ∑_{i≥1} A^{i-1} V Fᵢ w. Horner needs just one SpMV
    // per degree, rather than replaying b separate Krylov sequences.
    fn evaluate(
        &self,
        field: Zp64,
        higher: &[DenseMatrix<u64>],
        weights: &[u64],
        x: &mut Vec<u64>,
        scratch: &mut Vec<u64>,
        apply: &impl Fn(&[u64], &mut [u64]),
    ) -> Result<(), Cancelled> {
        let n = x.len();
        for (k, block) in higher.iter().rev().enumerate() {
            check_cancelled()?;
            if k != 0 {
                apply(x, scratch);
                std::mem::swap(x, scratch);
            }
            let rows = block.as_slice().chunks_exact(weights.len());
            for (row, v) in rows.zip(self.right.chunks_exact(n)) {
                let c = field.neg(field.dot_product_mod(row, weights));
                if c != 0 {
                    field.vec_fma_mod(x, v, c);
                }
            }
        }
        field.vec_sub_mod(x, &self.shift);
        Ok(())
    }
}

fn inverse_column(
    field: Zp64,
    constant: &DenseMatrix<u64>,
) -> Result<Option<DenseMatrix<u64>>, Cancelled> {
    let b = constant.rows();
    let Some(mut entries) = zeroes(b) else {
        return Ok(None);
    };
    entries[0] = 1;
    let unit = DenseMatrix::new(b, 1, entries).expect("first coordinate vector");
    match field.solve(constant, &unit) {
        Ok(weights) => Ok(weights),
        Err(FieldError::Cancelled(e)) => Err(e),
        Err(_) => Ok(None),
    }
}

fn zeroes(n: usize) -> Option<Vec<u64>> {
    let mut values = Vec::new();
    values.try_reserve_exact(n).ok()?;
    values.resize(n, 0);
    Some(values)
}

#[cfg(test)]
mod tests;
