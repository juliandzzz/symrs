//! Matrix Berlekamp–Massey via a shifted minimal approximant basis.

use crate::Zp64;
use crate::linear::DenseMatrix;
use symrs_core::{Cancelled, check_cancelled};

use super::zeroes;

/// A minimal right generator of a finite sequence of square blocks.
/// Supply the horizontal concatenation `[S₀ S₁ … Sₗ₋₁]` of `b × b` blocks
/// of canonical residues. Returns coefficient matrices `[F₀, …, F_d]`,
/// constant first, with shorter columns padded by zeros.
///
/// Each column `f` of degree `r` satisfies `Σ S_{t+i} f_i = 0` for all
/// `0 ≤ t < l-r`. The columns have independent leading vectors and minimum
/// total degree subject to those constraints. This describes the supplied
/// prefix only, not necessarily every continuation of it.
///
/// Returns `None` for zero width, incomplete blocks, noncanonical entries or
/// unaddressable workspace. Uses `O(b²(l+1))` space and `O(b³(l+1)²)` work.
pub fn minimal_matrix_generator(
    field: Zp64,
    sequence: &DenseMatrix<u64>,
) -> Result<Option<Vec<DenseMatrix<u64>>>, Cancelled> {
    check_cancelled()?;
    let b = sequence.rows();
    if b == 0
        || !sequence.cols().is_multiple_of(b)
        || sequence
            .as_slice()
            .iter()
            .any(|&v| v >= field.characteristic())
    {
        return Ok(None);
    }
    let Some(mut basis) = initial_basis(b) else {
        return Ok(None);
    };
    for end in (b..=sequence.cols()).step_by(b) {
        check_cancelled()?;
        for column in &mut basis {
            check_cancelled()?;
            column.discrepancy(field, sequence, end);
        }
        // The discrepancy map is onto (q = z^k e_i). Delaying its b pivots
        // gives a basis at order k+1: any solution there must have zero
        // pivot coordinates at z=0. The remaining b columns therefore span
        // every possible p(0), including the b unit vectors.
        for row in 0..b {
            check_cancelled()?;
            let Some((pivot, rest)) = select_pivot(&mut basis[row..], row) else {
                return Ok(None);
            };
            let inverse = field.inv(pivot.delta[row]).expect("nonzero field pivot");
            for col in rest {
                let factor = field.neg(field.mul(col.delta[row], inverse));
                if factor != 0 {
                    col.add_multiple(field, pivot, factor);
                }
            }
            if pivot.coeffs.try_reserve(b).is_err() {
                return Ok(None);
            }
            pivot.coeffs.resize(pivot.coeffs.len() + b, 0);
        }
    }
    Ok(coefficients(&basis[b..]))
}

// At order k the 2b columns (p,q) span S(z)p + q = 0 mod z^k,
// with shifted degree d = max(deg p, 1 + deg q). Keep only z^d p(1/z)
// (ascending powers, including zeros) and the discrepancy at order k.
struct Column {
    coeffs: Vec<u64>,
    delta: Vec<u64>,
}

impl Column {
    fn discrepancy(&mut self, field: Zp64, sequence: &DenseMatrix<u64>, end: usize) {
        // d = k+1 occurs only for a delayed pivot from the previous order
        // (initially a q unit). Its discrepancy survives the shift unchanged.
        // Otherwise deg q < d ≤ k, so only S p contributes.
        if self.coeffs.len() <= end {
            let start = end - self.coeffs.len();
            for (delta, row) in self
                .delta
                .iter_mut()
                .zip(sequence.as_slice().chunks_exact(sequence.cols()))
            {
                *delta = field.dot_product_mod(&row[start..end], &self.coeffs);
            }
        }
    }

    fn add_multiple(&mut self, field: Zp64, pivot: &Self, factor: u64) {
        // Reversal uses each column’s own degree, so align the high ends.
        let offset = self.coeffs.len() - pivot.coeffs.len();
        field.vec_fma_mod(&mut self.coeffs[offset..], &pivot.coeffs, factor);
        field.vec_fma_mod(&mut self.delta, &pivot.delta, factor);
    }
}

fn initial_basis(b: usize) -> Option<Vec<Column>> {
    crate::linear::dense_entry_count::<u64>(b, b)?;
    let count = b.checked_mul(2)?;
    let mut basis = Vec::new();
    basis.try_reserve_exact(count).ok()?;
    for i in 0..count {
        let mut delta = zeroes(b)?;
        let mut coeffs = zeroes(if i < b { count } else { b })?;
        if i < b {
            delta[i] = 1;
        } else {
            coeffs[i - b] = 1;
        }
        basis.push(Column { coeffs, delta });
    }
    Some(basis)
}

// Never add a higher-degree column to a lower-degree one. The shifted
// leading matrix stays nonsingular: a delay preserves its column and the
// equal-degree eliminations are elementary column operations. Thus any
// approximant of degree ≤ d uses only basis columns of degree ≤ d.
fn select_pivot(columns: &mut [Column], row: usize) -> Option<(&mut Column, &mut [Column])> {
    let (index, _) = columns
        .iter()
        .enumerate()
        .filter(|(_, c)| c.delta[row] != 0)
        .min_by_key(|(_, c)| c.coeffs.len())?;
    columns.swap(0, index);
    columns.split_first_mut()
}

fn coefficients(columns: &[Column]) -> Option<Vec<DenseMatrix<u64>>> {
    let b = columns.len();
    let len = columns.iter().map(|c| c.coeffs.len() / b).max()?;
    let cells = b.checked_mul(b)?;
    let mut result = Vec::new();
    result.try_reserve_exact(len).ok()?;
    for k in 0..len {
        let mut entries = zeroes(cells)?;
        for (j, column) in columns.iter().enumerate() {
            if let Some(chunk) = column.coeffs.chunks_exact(b).nth(k) {
                for (i, &v) in chunk.iter().enumerate() {
                    entries[i * b + j] = v;
                }
            }
        }
        result.push(DenseMatrix::new(b, b, entries).ok()?);
    }
    Some(result)
}
