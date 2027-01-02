//! Optional dimensional analysis over the immutable expression DAG.
//! No type annotations or runtime checks are added to ordinary scalar algebra.

mod buckingham;
mod constants;
mod dimension;
mod inference;
mod quantity;
mod restore;
mod scaling;

use num_rational::BigRational;
use std::collections::BTreeSet;
use symrs_algebra::linear::DenseMatrix;
use symrs_core::{Cancelled, Expr, ExprError, check_cancelled};
use thiserror::Error;

pub use buckingham::{PiGroup, buckingham_pi};
pub use constants::{codata, codata_uncertainty};
pub use dimension::{BaseDimension, Dimension, DimensionError};
pub use inference::{
    DimensionEnv, DimensionFormula, DimensionInference, DimensionMismatch, check_equation,
    infer_dimension,
};
pub use quantity::{Quantity, Unit, UnitError};
pub use restore::restore_natural_units;
pub use scaling::{CharacteristicScale, nondimensionalize, nondimensionalize_system};

/// Errors from static checking, dimensional reduction and unit restoration.
#[derive(Clone, Debug, Eq, PartialEq, Error)]
#[non_exhaustive]
pub enum AnalysisError {
    #[error(transparent)]
    Mismatch(#[from] Box<DimensionMismatch>),
    #[error("invalid dimensional operator: {0}")]
    InvalidOperator(Expr),
    #[error("invalid or conflicting characteristic scale for {0}")]
    InvalidScale(String),
    #[error("unknown physical constant: {0}")]
    UnknownConstant(String),
    #[error("dimensions have no solution in the requested basis")]
    Inconsistent,
    #[error("dimensions are not uniquely determined")]
    Underdetermined,
    #[error("dimensional linear algebra failed: {0}")]
    Algebra(String),
    #[error(transparent)]
    Dimension(#[from] DimensionError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
}

/// One column per quantity. Named axes follow the seven SI rows in lexical order.
pub fn dimension_matrix(
    dimensions: &[Dimension],
) -> Result<DenseMatrix<BigRational>, AnalysisError> {
    check_cancelled()?;
    let mut names = BTreeSet::new();
    let mut columns = Vec::with_capacity(dimensions.len());
    for dimension in dimensions {
        check_cancelled()?;
        let custom = dimension.custom_exponents();
        names.extend(custom.keys().cloned());
        columns.push((dimension.rational_exponents(), custom));
    }
    let names: Vec<_> = names.into_iter().collect();
    let rows = names
        .len()
        .checked_add(7)
        .ok_or_else(|| AnalysisError::Algebra("dimension matrix row overflow".into()))?;
    DenseMatrix::from_fn(rows, dimensions.len(), |row, col| {
        let (si, custom) = &columns[col];
        if row < 7 {
            si[row].clone()
        } else {
            custom.get(&names[row - 7]).cloned().unwrap_or_default()
        }
    })
    .map_err(|error| AnalysisError::Algebra(error.to_string()))
}

#[cfg(test)]
mod tests;
