//! Integer and parametric coefficient domains for Macaulay matrices.

use std::collections::BTreeMap;

use crate::curves::CurveError;
use crate::linear::exact_field::FieldError;
use crate::linear::{CanonicalRing, fraction_free};
use crate::polynomial::{CompactPoly, PolynomialError, SmallInt};

pub(super) fn determinant(
    rows: Vec<BTreeMap<usize, CompactPoly>>,
) -> Result<CompactPoly, CurveError> {
    if rows
        .iter()
        .flat_map(BTreeMap::values)
        .any(|p| !p.variables().is_empty())
    {
        return fraction_free::determinant_sparse(&CanonicalRing, rows)
            .map_err(|error| determinant_error(error, polynomial_error))?
            .ok_or(CurveError::Arithmetic("Macaulay column out of bounds"));
    }

    // Keep constant fibers in the inline/wide integer domain.
    let integers: Vec<BTreeMap<usize, SmallInt>> = rows
        .into_iter()
        .map(|row| {
            row.into_iter()
                .filter_map(|(index, p)| {
                    p.leading_coefficient().map(|value| (index, value.clone()))
                })
                .collect()
        })
        .collect();
    let value = fraction_free::determinant_sparse(&CanonicalRing, integers)
        .map_err(|error| determinant_error(error, |never| match never {}))?
        .ok_or(CurveError::Arithmetic("Macaulay column out of bounds"))?;
    Ok(CompactPoly::constant(Vec::new(), value))
}

fn determinant_error<E>(
    error: FieldError<E>,
    arithmetic: impl FnOnce(E) -> CurveError,
) -> CurveError {
    match error {
        FieldError::Cancelled(e) => e.into(),
        FieldError::Arithmetic(e) => arithmetic(e),
        FieldError::NonUnit => CurveError::Arithmetic("non-exact Bareiss division"),
        FieldError::Shape(_) => CurveError::LimitExceeded("Macaulay matrix order"),
    }
}

pub(super) fn exact_quotient(
    numerator: &CompactPoly,
    divisor: &CompactPoly,
) -> Result<CompactPoly, CurveError> {
    numerator
        .div_exact(divisor)
        .map_err(polynomial_error)?
        .ok_or(CurveError::Arithmetic("Macaulay quotient is not exact"))
}

fn polynomial_error(error: PolynomialError) -> CurveError {
    match error {
        PolynomialError::Cancelled(e) => e.into(),
        PolynomialError::ExponentOverflow => {
            CurveError::LimitExceeded("Macaulay polynomial exponent")
        }
        PolynomialError::ResourceLimit(_) => {
            CurveError::LimitExceeded("Macaulay polynomial workspace")
        }
        _ => CurveError::Arithmetic("Macaulay polynomial arithmetic failed"),
    }
}
