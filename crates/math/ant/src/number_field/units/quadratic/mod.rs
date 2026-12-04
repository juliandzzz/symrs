//! Quadratic units under the embedding with positive square root.

use num_bigint::BigInt;
use num_rational::BigRational;

use super::{NumberField, NumberFieldElement, UnitGroupLimits};
use crate::{AntError, Result};

/// Returns the trace and least unit greater than one.
pub(in crate::number_field) fn fundamental_unit(
    field: &NumberField,
    limits: UnitGroupLimits,
) -> Result<(BigInt, NumberFieldElement)> {
    let d = field.discriminant();
    // For u > 1, y√D = u − N(u)/u. The y-values order the units:
    // even the upper end of a band has u + 1/u < y√D + 2 < (y + 1)√D.
    let mut remaining = limits.max_candidates;
    let mut y = BigInt::from(1);
    loop {
        let dy2 = d * &y * &y;
        for x2 in [&dy2 - 4_u32, &dy2 + 4_u32] {
            remaining = remaining
                .checked_sub(1)
                .ok_or(AntError::ResourceLimit("quadratic unit search candidates"))?;
            let x = x2.sqrt();
            if &x * &x == x2 {
                let unit = element(field, &x, &y)?;
                return Ok((x, unit));
            }
        }
        y += 1_u32;
    }
}

/// Expresses `(x + y√D)/2` in the defining power basis.
pub(in crate::number_field) fn element(
    field: &NumberField,
    x: &BigInt,
    y: &BigInt,
) -> Result<NumberFieldElement> {
    let index = field.index();
    let a = &field.polynomial()[1];
    field.element(vec![
        BigRational::new(x * index + y * a, index * 2_u32),
        BigRational::new(y.clone(), index.clone()),
    ])
}
