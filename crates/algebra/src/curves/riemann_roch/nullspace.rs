use num_rational::BigRational;

use crate::RationalFunction;
use crate::curves::CurveError;
use crate::linear::matrix::{RationalFunctionMatrix, RationalFunctionMatrixError};

pub(super) fn solve(
    width: usize,
    rows: Vec<Vec<BigRational>>,
    max_entries: usize,
) -> Result<Vec<Vec<BigRational>>, CurveError> {
    let height = rows.len();
    check_shape(width, height, max_entries)?;
    check_shape(width, width, max_entries)?;
    let entries = rows
        .into_iter()
        .flatten()
        .map(RationalFunction::from_rational)
        .collect();
    let matrix = RationalFunctionMatrix::new(height, width, entries)
        .and_then(|matrix| matrix.nullspace_basis())
        .map_err(|error| match error {
            RationalFunctionMatrixError::Cancelled(e) => e.into(),
            _ => CurveError::Arithmetic("Riemann–Roch rational nullspace"),
        })?;
    check_shape(matrix.rows(), matrix.columns(), max_entries)?;
    (0..matrix.columns())
        .map(|column| {
            (0..matrix.rows())
                .map(|row| {
                    matrix[(row, column)]
                        .as_rational()
                        .ok_or(CurveError::Arithmetic(
                            "non-rational Riemann–Roch coefficient",
                        ))
                })
                .collect()
        })
        .collect()
}

pub(super) fn check_shape(width: usize, height: usize, limit: usize) -> Result<(), CurveError> {
    if width.checked_mul(height).is_none_or(|entries| {
        entries > limit || std::alloc::Layout::array::<RationalFunction>(entries).is_err()
    }) {
        return Err(CurveError::LimitExceeded("Riemann–Roch matrix entries"));
    }
    Ok(())
}
