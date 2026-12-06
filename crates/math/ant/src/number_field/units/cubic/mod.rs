//! Exact coefficient bounds and unit search for complex cubics.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::{NumberField, NumberFieldElement, UnitGroupLimits};
use crate::{AntError, Result};

pub(in crate::number_field) struct CubicBounds {
    root_bound: BigRational,
    coordinate_factors: [BigRational; 3],
}

impl CubicBounds {
    pub(in crate::number_field) fn new(field: &NumberField) -> Self {
        let f = field.polynomial();
        let r = root_bound(&f[..3]);
        let a = f[2].abs();
        let b = f[1].abs();
        let numerators = [b + &a * &r + &r * &r, a + &r, BigInt::one()];
        let basis = field.integral_basis();
        // Lagrange interpolation has denominator f'(β_i), whose inverse
        // magnitude is |β_j−β_k|/√|disc(f)|. Cramer's rule for integral
        // coordinates cancels the index against √|disc(f)|/√|D_K|.
        let scale = BigRational::new(&r * 2_u32, field.discriminant().abs().sqrt());
        let coordinate_factors = std::array::from_fn(|i| {
            let row1 = &basis[(i + 1) % 3];
            let row2 = &basis[(i + 2) % 3];
            let weighted_minors: BigRational = (0..3)
                .map(|j| {
                    let k = (j + 1) % 3;
                    let l = (j + 2) % 3;
                    (&row1[k] * &row2[l] - &row1[l] * &row2[k]).abs() * &numerators[j]
                })
                .sum();
            &scale * weighted_minors
        });
        Self {
            root_bound: BigRational::from_integer(r),
            coordinate_factors,
        }
    }

    pub(in crate::number_field) fn real_upper_bound(
        &self,
        unit: &NumberFieldElement,
    ) -> BigRational {
        unit.coefficients()
            .iter()
            .rev()
            .fold(BigRational::zero(), |value, coefficient| {
                value * &self.root_bound + coefficient.abs()
            })
    }

    pub(in crate::number_field) fn coefficient_box(
        &self,
        embedding_sum: &BigRational,
    ) -> Result<[i64; 3]> {
        let mut bounds = [0; 3];
        for (bound, factor) in bounds.iter_mut().zip(&self.coordinate_factors) {
            *bound =
                (factor * embedding_sum)
                    .to_integer()
                    .to_i64()
                    .ok_or(AntError::ResourceLimit(
                        "cubic coefficient bound exceeds i64",
                    ))?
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
        let bounds = self.coefficient_box(&(self.real_upper_bound(&best) + BigInt::from(2)))?;
        for coordinates in coordinates_in_box(bounds) {
            charge_candidate(&mut remaining)?;
            let candidate = field.integral_element(&coordinates.map(BigInt::from))?;
            if candidate.norm().abs().is_one()
                && candidate.sub(&one)?.norm().is_positive()
                && best.sub(&candidate)?.norm().is_positive()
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

fn root_bound(coefficients: &[BigInt]) -> BigInt {
    let [c, b, a] = std::array::from_fn(|i| coefficients[i].abs());
    let mut lower = BigInt::one();
    let mut upper = (&a + &b + &c).min((&a).max(&b).max(&c) + 1_u32);
    // For |z| greater than a radius satisfying the inequality below,
    // the cubic term strictly dominates the sum of the others.
    while lower < upper {
        let radius = (&lower + &upper) / 2_u32;
        if &radius * &radius * &radius >= (&a * &radius + &b) * &radius + &c {
            upper = radius;
        } else {
            lower = radius + 1_u32;
        }
    }
    lower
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
            if unit.norm().abs().is_one() && unit.sub(one)?.norm().is_positive() {
                return Ok(unit);
            }
        }
    }
    unreachable!("finite candidate budget")
}

fn charge_candidate(remaining: &mut usize) -> Result<()> {
    *remaining = remaining
        .checked_sub(1)
        .ok_or(AntError::ResourceLimit("cubic unit search candidates"))?;
    Ok(())
}
