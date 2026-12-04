//! Yang–Baxter identity for arbitrary two-site operators over a rational-function field.

use symrs_algebra::{RationalFunction, RationalFunctionError, RationalFunctionMatrix};
use thiserror::Error;

/// First nonzero matrix element in input-major, lexicographic tensor-basis order.
#[derive(Debug, PartialEq, Eq)]
pub struct YangBaxterDefect {
    pub input: [usize; 3],
    pub output: [usize; 3],
    /// Left-hand matrix element minus the corresponding right-hand element.
    pub residual: RationalFunction,
}

#[derive(Debug, Error)]
pub enum YangBaxterError {
    #[error("expected three d²-by-d² matrices for the same nonzero site dimension, got {0:?}")]
    IncompatibleShapes([(usize, usize); 3]),
    #[error(transparent)]
    Arithmetic(#[from] RationalFunctionError),
}

/// Compare `R₁₂(u−v) R₁₃(u) R₂₃(v)` with its reverse. `None` certifies equality.
///
/// Supply the three *two-site* matrices at the respective spectral arguments,
/// using `i*d+j` for the index of `|i,j⟩`. Parameters need not be numerical or
/// independent. Equality is in the rational-function field (away from poles),
/// not at sampled spectral points. The factors need not obey ice or symmetry rules.
pub fn verify_yang_baxter(
    difference: &RationalFunctionMatrix,
    first: &RationalFunctionMatrix,
    second: &RationalFunctionMatrix,
) -> Result<Option<YangBaxterDefect>, YangBaxterError> {
    let shapes = [difference.shape(), first.shape(), second.shape()];
    let d = shapes[0].0.isqrt();
    let n = d * d;
    if d == 0 || shapes != [(n, n); 3] {
        return Err(YangBaxterError::IncompatibleShapes(shapes));
    }
    // The supplied matrices already contain d⁴ entries, so d³ fits in usize.
    let factors = [(second, [1, 2]), (first, [0, 2]), (difference, [0, 1])];
    for input in 0..n * d {
        let mut basis = vec![RationalFunction::zero(); n * d];
        basis[input] = RationalFunction::one();
        let lhs = apply_product(basis.clone(), d, factors)?;
        let rhs = apply_product(basis, d, factors.into_iter().rev())?;
        for (output, (l, r)) in lhs.into_iter().zip(rhs).enumerate() {
            if l != r {
                return Ok(Some(YangBaxterDefect {
                    input: digits(input, d),
                    output: digits(output, d),
                    residual: l.sub(&r)?,
                }));
            }
        }
    }
    Ok(None)
}

fn apply_product<'a>(
    mut state: Vec<RationalFunction>,
    d: usize,
    factors: impl IntoIterator<Item = (&'a RationalFunctionMatrix, [usize; 2])>,
) -> Result<Vec<RationalFunction>, RationalFunctionError> {
    for (matrix, [i, j]) in factors {
        let mut next = vec![RationalFunction::zero(); state.len()];
        for (component, coefficient) in state.iter().enumerate().filter(|(_, c)| !c.is_zero()) {
            let mut out = digits(component, d);
            let column = out[i] * d + out[j];
            for (row, entries) in matrix.iter_rows().enumerate() {
                let weight = &entries[column];
                if !weight.is_zero() {
                    out[i] = row / d;
                    out[j] = row % d;
                    let index = (out[0] * d + out[1]) * d + out[2];
                    next[index] = next[index].add(&weight.mul(coefficient)?)?;
                }
            }
        }
        state = next;
    }
    Ok(state)
}

fn digits(index: usize, d: usize) -> [usize; 3] {
    [index / (d * d), index / d % d, index % d]
}

#[cfg(test)]
mod tests;
