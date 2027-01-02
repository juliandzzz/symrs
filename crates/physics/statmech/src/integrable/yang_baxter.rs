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
mod tests {
    use super::*;
    use symrs_algebra::RationalFunctionMatrixError;
    use symrs_core::Symbol;

    fn basis_map(
        d: usize,
        permute: impl Fn(usize, usize) -> (usize, usize),
        scale: &RationalFunction,
    ) -> Result<RationalFunctionMatrix, RationalFunctionMatrixError> {
        let n = d * d;
        let mut entries = vec![RationalFunction::zero(); n * n];
        for input in 0..n {
            let (a, b) = permute(input / d, input % d);
            entries[(a * d + b) * n + input] = scale.clone();
        }
        RationalFunctionMatrix::new(n, n, entries)
    }

    #[test]
    fn difference_argument_is_checked_as_an_identity_not_at_a_single_point()
    -> Result<(), Box<dyn std::error::Error>> {
        let u = RationalFunction::variable(Symbol::new("u"));
        let v = RationalFunction::variable(Symbol::new("v"));
        let eta = RationalFunction::variable(Symbol::new("eta"));
        let exchange = basis_map(2, |i, j| (j, i), &eta)?;
        let yang = |x: &RationalFunction| basis_map(2, |i, j| (i, j), x)?.add(&exchange);
        let (a, b) = (yang(&u)?, yang(&v)?);
        assert!(verify_yang_baxter(&yang(&u.sub(&v)?)?, &a, &b)?.is_none());
        assert!(verify_yang_baxter(&yang(&u.add(&v)?)?, &a, &b)?.is_some());
        Ok(())
    }

    #[test]
    fn three_color_permutation_with_a_formal_pole() -> Result<(), Box<dyn std::error::Error>> {
        let one = RationalFunction::one();
        let scale = one.div(&RationalFunction::variable(Symbol::new("x")))?;
        let swap = basis_map(3, |i, j| (j, i), &one)?;
        let scaled = basis_map(3, |i, j| (j, i), &scale)?;
        assert!(verify_yang_baxter(&scaled, &swap, &swap)?.is_none());
        Ok(())
    }

    #[test]
    fn nonsymmetric_vertex_returns_the_exact_offending_transition()
    -> Result<(), Box<dyn std::error::Error>> {
        let cnot = basis_map(2, |i, j| (i, i ^ j), &RationalFunction::one())?;
        assert_eq!(
            verify_yang_baxter(&cnot, &cnot, &cnot)?,
            Some(YangBaxterDefect {
                input: [1, 0, 0],
                output: [1, 1, 0],
                residual: RationalFunction::one().neg()
            })
        );
        Ok(())
    }

    #[test]
    fn reject_shapes_that_are_not_two_identical_tensor_factors()
    -> Result<(), RationalFunctionMatrixError> {
        let three = RationalFunctionMatrix::identity(3)?;
        assert!(matches!(
            verify_yang_baxter(&three, &three, &three),
            Err(YangBaxterError::IncompatibleShapes(_))
        ));
        let four = RationalFunctionMatrix::identity(4)?;
        assert!(matches!(
            verify_yang_baxter(&four, &three, &four),
            Err(YangBaxterError::IncompatibleShapes(_))
        ));
        Ok(())
    }
}
