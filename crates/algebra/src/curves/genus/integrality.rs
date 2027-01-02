//! Geometric integrality via the rank of the rational logarithmic-form system.

use num_bigint::BigInt;

use crate::linear::sparse_matrix::{
    SparseMatrixError, SparseMatrixLimits, SparseRationalFunctionMatrix,
};
use crate::rational::rational_function::RationalFunction;

use super::CurveError;
use super::model::{Terms, maximum_degree};

pub(super) fn certify(
    affine: &Terms<2>,
    degree: u32,
    limits: SparseMatrixLimits,
) -> Result<(), CurveError> {
    if maximum_degree(affine) != degree {
        return Err(CurveError::InvalidInput(
            "the curve has a component at infinity",
        ));
    }
    // Over an algebraic closure, closed forms (G dx + H dy)/f with
    // deg(G), deg(H) < deg(f) are spanned, for reduced f, by df_i/f_i.
    // A repeated f_i also admits d(1/f_i), forcing nullity greater than one.
    let monomials = triangular(degree)?;
    let columns = monomials
        .checked_mul(2)
        .ok_or(CurveError::LimitExceeded("integrality matrix columns"))?;
    let row_degree = degree
        .checked_mul(2)
        .ok_or(CurveError::LimitExceeded("integrality matrix row degree"))?;
    let rows = triangular(row_degree - 1)?;
    let entries = (0..degree)
        .flat_map(|total| (0..=total).map(move |x| (x, total - x)))
        .enumerate()
        .flat_map(|(column, (i, j))| {
            affine.iter().flat_map(move |(&[a, b], coefficient)| {
                let g = i64::from(j) - i64::from(b);
                let h = i64::from(a) - i64::from(i);
                [
                    (g != 0).then(|| ([a + i, b + j - 1], column, coefficient * BigInt::from(g))),
                    (h != 0).then(|| {
                        (
                            [a + i - 1, b + j],
                            column + monomials,
                            coefficient * BigInt::from(h),
                        )
                    }),
                ]
                .into_iter()
                .flatten()
                .map(|([x, y], column, value)| {
                    // Every row index is below the already checked row count.
                    let n = u64::from(x + y);
                    let row = (n * (n + 1) / 2) as usize + x as usize;
                    (row, column, RationalFunction::from_rational(value))
                })
            })
        });
    let rank =
        SparseRationalFunctionMatrix::from_triplets_with_limits(rows, columns, entries, limits)
            .and_then(|system| system.rank_with_limits(limits))
            .map_err(matrix_error)?;
    if rank != columns - 1 {
        return Err(CurveError::InvalidInput(
            "the plane curve is not geometrically integral",
        ));
    }
    Ok(())
}

fn triangular(n: u32) -> Result<usize, CurveError> {
    let n = u64::from(n);
    usize::try_from(n * (n + 1) / 2)
        .map_err(|_| CurveError::LimitExceeded("integrality matrix dimension"))
}

fn matrix_error(error: SparseMatrixError) -> CurveError {
    match error {
        SparseMatrixError::Cancelled(e) => e.into(),
        SparseMatrixError::ResourceLimit { .. } | SparseMatrixError::DimensionOverflow { .. } => {
            CurveError::LimitExceeded("absolute irreducibility rank computation")
        }
        _ => CurveError::Arithmetic("absolute irreducibility rank computation"),
    }
}
