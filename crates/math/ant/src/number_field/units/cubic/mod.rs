//! Exact coefficient bounds and unit search for complex cubics.

use crate::number_field::embeddings::Embeddings;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive};
use symrs_algebra::high_precision::BinaryPrecision;

use super::{NumberField, NumberFieldElement, UnitGroupLimits};
use crate::{AntError, Result};

pub(in crate::number_field) struct CubicBounds {
    embeddings: Embeddings,
}

impl CubicBounds {
    pub(in crate::number_field) fn new(field: &NumberField) -> Result<Self> {
        // Horner evaluation of the translated basis can cancel the full height.
        let height = field.0.modulus.coefficient_bits();
        let bits = u32::try_from(height)
            .ok()
            .and_then(|h| h.checked_mul(2)?.checked_add(64))
            .ok_or(AntError::ResourceLimit("cubic embedding precision"))?;
        Ok(Self {
            embeddings: Embeddings::new(field, BinaryPrecision::new(bits)?)?,
        })
    }

    pub(in crate::number_field) fn real_upper_bound(
        &self,
        unit: &NumberFieldElement,
    ) -> Result<BigRational> {
        Ok(self.embeddings.coordinates(unit)?[0].upper())
    }

    pub(in crate::number_field) fn coefficient_box(
        &self,
        field: &NumberField,
        unit_upper: &BigRational,
        scale: &BigInt,
    ) -> Result<[i64; 3]> {
        let radius = BigRational::from_integer(scale.clone());
        let widths = self
            .embeddings
            .integral_box(field, &[unit_upper * scale, radius.clone(), radius])?;
        let mut bounds = [0; 3];
        for (bound, width) in bounds.iter_mut().zip(widths) {
            *bound = width.to_i64().ok_or(AntError::ResourceLimit(
                "cubic coefficient bound exceeds i64",
            ))?;
        }
        Ok(bounds)
    }

    pub(in crate::number_field) fn fundamental_unit(
        &self,
        field: &NumberField,
        limits: UnitGroupLimits,
    ) -> Result<NumberFieldElement> {
        let one = field.one();
        let mut remaining = limits.max_candidates;
        let mut best = find_seed_unit(field, &one, &mut remaining)?;
        // A unit with 1 < σ_real(u) ≤ σ_real(best) has |σ_complex(u)| < 1.
        let bounds = self.coefficient_box(field, &self.real_upper_bound(&best)?, &BigInt::one())?;
        for coordinates in coordinates_in_box(bounds) {
            charge_candidate(&mut remaining)?;
            let candidate = field.integral_element(&coordinates.map(BigInt::from))?;
            if candidate.norm()?.abs().is_one()
                && candidate.sub(&one)?.norm()?.is_positive()
                && best.sub(&candidate)?.norm()?.is_positive()
            {
                best = candidate;
            }
        }
        Ok(best)
    }
}

pub(in crate::number_field) fn coordinates_in_box(
    [x, y, z]: [i64; 3],
) -> impl Iterator<Item = [i64; 3]> {
    (-x..=x).flat_map(move |a| (-y..=y).flat_map(move |b| (-z..=z).map(move |c| [a, b, c])))
}

fn find_seed_unit(
    field: &NumberField,
    one: &NumberFieldElement,
    remaining: &mut usize,
) -> Result<NumberFieldElement> {
    // In signature (1,1), the order at the real place is the sign of the
    // difference's norm; complex embeddings contribute a positive factor.
    for radius in 1_i64.. {
        for coordinates in coordinates_in_box([radius; 3]) {
            if !coordinates.iter().any(|a| a.abs() == radius) {
                continue;
            }
            charge_candidate(remaining)?;
            let unit = field.integral_element(&coordinates.map(BigInt::from))?;
            if unit.norm()?.abs().is_one() && unit.sub(one)?.norm()?.is_positive() {
                return Ok(unit);
            }
        }
    }
    unreachable!("finite candidate budget")
}

fn charge_candidate(remaining: &mut usize) -> Result<()> {
    symrs_core::check_cancelled()?;
    *remaining = remaining
        .checked_sub(1)
        .ok_or(AntError::ResourceLimit("cubic unit search candidates"))?;
    Ok(())
}
