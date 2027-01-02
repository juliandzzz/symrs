use symrs::math::simplify::ExprFieldBridge;
use symrs_algebra::{RationalFunction, RationalFunctionMatrix};
use symrs_core::Expr;

use super::{DualityError, Matrix};

pub(super) fn lower_matrix(
    scalars: &mut ExprFieldBridge,
    matrix: &Matrix,
) -> Result<RationalFunctionMatrix, DualityError> {
    let (rows, columns) = matrix.shape();
    let mut entries = Vec::new();
    for r in 0..rows {
        for c in 0..columns {
            entries.push(match matrix.get(r, c) {
                Some(value) => scalars.intern_expr(value)?,
                None => RationalFunction::zero(),
            });
        }
    }
    Ok(RationalFunctionMatrix::new(rows, columns, entries)?)
}

pub(super) fn negate(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}

pub(super) fn subtract(left: Expr, right: Expr) -> Expr {
    Expr::add([left, negate(right)])
}

pub(super) fn square(value: &Expr) -> Expr {
    Expr::mul([value.clone(), value.clone()])
}
