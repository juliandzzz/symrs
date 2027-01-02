//! Certify a tighter Hadamard bound after a triangular change of rows.
//! Floating-point orthogonalization only proposes integer coefficients;
//! all rows and norms used in the proof are recomputed exactly.

use num_bigint::BigInt;
use num_traits::{One, ToPrimitive};
use symrs_core::{Cancelled, check_cancelled};

use super::DenseMatrix;

// A few guard bits make the row directions insensitive to rounding. The
// size of this dyadic grid affects the quality, never validity, of the bound.
const SHIFT: usize = 12;
const SCALE: i32 = 1 << SHIFT;

/// If `T` is lower triangular with diagonal `SCALE`, then
/// `det(A)^2 <= product_i ||(T A)_i||^2 / SCALE^(2n)`. Truncation is safe
/// because det(A)^2 is integral. Return None if the word proof does not fit.
pub(super) fn refined_bound(a: &DenseMatrix<BigInt>) -> Result<Option<BigInt>, Cancelled> {
    let n = a.rows();
    let mut entries = Vec::with_capacity(a.as_slice().len());
    let mut max = 0_u64;
    for x in a.as_slice() {
        let Some(v) = x.to_i32() else {
            return Ok(None);
        };
        max = max.max(u64::from(v.unsigned_abs()));
        entries.push(v);
    }
    if max == 0 {
        return Ok(None);
    }
    // Every partial sum fits i64 and the sum of all n squares fits u128.
    let limit = (u128::MAX / n as u128).isqrt().min(i64::MAX as u128) as u64 / max;
    let mut orthogonal = Vec::<Direction>::with_capacity(n);
    let mut bound = BigInt::one();
    let mut exact = vec![0_i64; n];
    for (i, row) in entries.chunks_exact(n).enumerate() {
        check_cancelled()?;
        let direction = Direction::project(row, i, &orthogonal);
        let Some(coeffs) = direction.rounded(limit) else {
            return Ok(None);
        };
        exact.fill(0);
        for (src, &k) in entries.chunks_exact(n).zip(&coeffs) {
            for (dst, &v) in exact.iter_mut().zip(src) {
                *dst += i64::from(k) * i64::from(v);
            }
        }
        let square = exact
            .iter()
            .map(|x| u128::from(x.unsigned_abs()).pow(2))
            .sum::<u128>();
        bound *= square;
        orthogonal.push(direction);
    }
    Ok(Some(bound >> (2 * SHIFT * n)))
}

struct Direction {
    row: Vec<f64>,
    transform: Vec<f64>,
    norm_squared: f64,
}

impl Direction {
    fn project(row: &[i32], i: usize, previous: &[Self]) -> Self {
        let mut row: Vec<_> = row.iter().map(|&x| f64::from(x)).collect();
        let mut transform = vec![0.0; i];
        for dir in previous {
            let dot: f64 = row.iter().zip(&dir.row).map(|(x, y)| x * y).sum();
            let ratio = dot / dir.norm_squared;
            for (x, y) in row.iter_mut().zip(&dir.row) {
                *x -= ratio * y;
            }
            for (x, y) in transform.iter_mut().zip(&dir.transform) {
                *x -= ratio * y;
            }
        }
        transform.push(f64::from(SCALE));
        let norm_squared = row.iter().map(|x| x * x).sum();
        Self {
            row,
            transform,
            norm_squared,
        }
    }

    fn rounded(&self, mut remaining: u64) -> Option<Vec<i32>> {
        let mut coeffs = Vec::with_capacity(self.transform.len());
        for x in &self.transform {
            let k = x.round().to_i32()?;
            remaining = remaining.checked_sub(u64::from(k.unsigned_abs()))?;
            coeffs.push(k);
        }
        Some(coeffs)
    }
}
