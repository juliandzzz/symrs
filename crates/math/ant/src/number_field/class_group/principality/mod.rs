//! Complete principality tests by bounded norm search in rank at most one.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::ClassGroupLimits;
use crate::number_field::units::{
    CubicBounds, coordinates_in_box, quadratic_element, quadratic_unit,
};
use crate::number_field::{IntegralIdeal, NumberField, NumberFieldElement};
use crate::{AntError, Result};

pub(crate) struct Principality<'a> {
    field: &'a NumberField,
    embeddings: Embeddings,
    remaining: usize,
}

enum Embeddings {
    Rational,
    ImaginaryQuadratic,
    RealQuadratic {
        unit_upper: BigInt,
    },
    ComplexCubic {
        bounds: Box<CubicBounds>,
        unit_upper: BigRational,
    },
}

impl<'a> Principality<'a> {
    pub(crate) fn new(field: &'a NumberField, limits: ClassGroupLimits) -> Result<Self> {
        let embeddings = match field.signature() {
            (1, 0) => Embeddings::Rational,
            (0, 1) => Embeddings::ImaginaryQuadratic,
            (2, 0) => {
                let (trace, _) = quadratic_unit(field, limits.unit_limits)?;
                Embeddings::RealQuadratic {
                    unit_upper: trace + 1_u32,
                }
            }
            (1, 1) => {
                let bounds = CubicBounds::new(field);
                let unit = bounds.fundamental_unit(field, limits.unit_limits)?;
                let unit_upper = bounds.real_upper_bound(&unit);
                Embeddings::ComplexCubic {
                    bounds: Box::new(bounds),
                    unit_upper,
                }
            }
            _ => return Err(AntError::Unsupported("class group for this signature")),
        };
        Ok(Self {
            field,
            embeddings,
            remaining: limits.max_principality_candidates,
        })
    }

    pub(super) fn is_principal(&mut self, ideal: &IntegralIdeal) -> Result<bool> {
        Ok(self.generator(ideal)?.is_some())
    }

    pub(crate) fn generator(
        &mut self,
        ideal: &IntegralIdeal,
    ) -> Result<Option<NumberFieldElement>> {
        let norm = ideal.norm();
        if norm.is_one() {
            return Ok(Some(self.field.one()));
        }
        let d = self.field.discriminant();
        match &self.embeddings {
            Embeddings::Rational => Ok(Some(
                self.field
                    .element(vec![BigRational::from_integer(norm.clone())])?,
            )),
            Embeddings::ImaginaryQuadratic => {
                let y_bound = ((norm * 4_u32) / (-d)).sqrt();
                quadratic_search(self.field, ideal, y_bound, false, &mut self.remaining)
            }
            Embeddings::RealQuadratic { unit_upper } => {
                // Balancing by powers of ε bounds both conjugates by √(N ε).
                let y_bound = ((norm * unit_upper * 4_u32) / d).sqrt();
                quadratic_search(self.field, ideal, y_bound, true, &mut self.remaining)
            }
            Embeddings::ComplexCubic { bounds, unit_upper } => {
                // Scale a generator so N^(1/3) ≤ |σ_real(γ)| < ε·N^(1/3).
                // Then |σ_complex(γ)| ≤ N^(1/3).
                let root = norm.cbrt();
                let scale = if &root * &root * &root == *norm {
                    root
                } else {
                    root + 1_u32
                };
                let embedding_sum = (unit_upper + BigInt::from(2)) * scale;
                let box_widths = bounds.coefficient_box(&embedding_sum)?;
                let target_norm = BigRational::from_integer(norm.clone());
                for coordinates in coordinates_in_box(box_widths) {
                    charge(&mut self.remaining)?;
                    let candidate = self
                        .field
                        .integral_element(&coordinates.map(BigInt::from))?;
                    if candidate.norm().abs() == target_norm && ideal.contains(&candidate)? {
                        return Ok(Some(candidate));
                    }
                }
                Ok(None)
            }
        }
    }
}

fn quadratic_search(
    field: &NumberField,
    ideal: &IntegralIdeal,
    y_bound: BigInt,
    signed_norm: bool,
    remaining: &mut usize,
) -> Result<Option<NumberFieldElement>> {
    let d = field.discriminant();
    let four_norm = ideal.norm() * 4_u32;
    let mut y = BigInt::zero();
    while y <= y_bound {
        let dy2 = d * &y * &y;
        let x_squares =
            std::iter::once(&dy2 + &four_norm).chain(signed_norm.then(|| dy2 - &four_norm));
        for x2 in x_squares {
            charge(remaining)?;
            if x2.is_negative() {
                continue;
            }
            let x = x2.sqrt();
            if &x * &x != x2 {
                continue;
            }
            // Overall sign is immaterial, but conjugate generators both matter.
            for x in std::iter::once(x.clone()).chain((!y.is_zero() && !x.is_zero()).then(|| -x)) {
                let candidate = quadratic_element(field, &x, &y)?;
                if ideal.contains(&candidate)? {
                    return Ok(Some(candidate));
                }
            }
        }
        y += 1_u32;
    }
    Ok(None)
}

fn charge(remaining: &mut usize) -> Result<()> {
    *remaining = remaining.checked_sub(1).ok_or(AntError::ResourceLimit(
        "class group principality candidates",
    ))?;
    Ok(())
}
