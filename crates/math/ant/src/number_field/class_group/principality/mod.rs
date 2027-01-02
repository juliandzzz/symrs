//! Complete principality tests by quadratic form reduction or bounded norm search.

mod archimedean;

use archimedean::Archimedean;

use num_bigint::BigInt;
use num_integer::Integer;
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
    General(Archimedean),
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
                let bounds = CubicBounds::new(field)?;
                let unit = bounds.fundamental_unit(field, limits.unit_limits)?;
                let unit_upper = bounds.real_upper_bound(&unit)?;
                Embeddings::ComplexCubic {
                    bounds: Box::new(bounds),
                    unit_upper,
                }
            }
            _ => Embeddings::General(Archimedean::new(limits.unit_limits)),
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
        match &mut self.embeddings {
            Embeddings::General(search) => search.generator(ideal, &mut self.remaining),
            Embeddings::Rational => Ok(Some(
                self.field
                    .element(vec![BigRational::from_integer(norm.clone())])?,
            )),
            Embeddings::ImaginaryQuadratic => {
                imaginary_quadratic_generator(ideal, &mut self.remaining)
            }
            Embeddings::RealQuadratic { unit_upper } => {
                // Balancing by powers of ε bounds both conjugates by √(N ε).
                let y_bound = ((norm * &*unit_upper * 4_u32) / self.field.discriminant()).sqrt();
                real_quadratic_search(self.field, ideal, y_bound, &mut self.remaining)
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

                let box_widths = bounds.coefficient_box(self.field, unit_upper, &scale)?;
                let target_norm = BigRational::from_integer(norm.clone());
                for coordinates in coordinates_in_box(box_widths) {
                    charge(&mut self.remaining)?;
                    let candidate = self
                        .field
                        .integral_element(&coordinates.map(BigInt::from))?;
                    if candidate.norm()?.abs() == target_norm && ideal.contains(&candidate)? {
                        return Ok(Some(candidate));
                    }
                }
                Ok(None)
            }
        }
    }
}

fn imaginary_quadratic_generator(
    ideal: &IntegralIdeal,
    remaining: &mut usize,
) -> Result<Option<NumberFieldElement>> {
    let field = ideal.field();
    let mut u = ideal.hnf_basis()[0].clone();
    let mut v = ideal.hnf_basis()[1].clone();
    // N(xu + yv) = ax² + bxy + cy². Multiplication determinants work
    // in any maximal-order basis, including ones not starting with 1.
    let norm = |w: &[BigInt]| {
        let first = field.0.order.product_by_basis(0, w);
        let second = field.0.order.product_by_basis(1, w);
        &first[0] * &second[1] - &first[1] * &second[0]
    };
    let mut a = norm(&u);
    let mut c = norm(&v);
    let mut b = norm(&[&u[0] + &v[0], &u[1] + &v[1]]) - &a - &c;
    loop {
        charge(remaining)?;
        if &a == ideal.norm() {
            return Ok(Some(field.integral_element(&u)?));
        }
        // Gauss reduction: v ← v − qu makes |b| ≤ a. If c ≥ a now,
        // u is shortest, so no element of this ideal can generate it.
        let q = (&b + &a).div_floor(&(&a * 2_u32));
        let qa = &q * &a;
        c -= &q * (&b - &qa);
        if c >= a {
            return Ok(None);
        }
        b -= qa * 2_u32;
        for (x, y) in v.iter_mut().zip(&u) {
            *x -= &q * y;
        }
        std::mem::swap(&mut u, &mut v);
        std::mem::swap(&mut a, &mut c);
    }
}

fn real_quadratic_search(
    field: &NumberField,
    ideal: &IntegralIdeal,
    y_bound: BigInt,
    remaining: &mut usize,
) -> Result<Option<NumberFieldElement>> {
    let d = field.discriminant();
    let four_norm = ideal.norm() * 4_u32;
    let mut y = BigInt::zero();
    while y <= y_bound {
        let dy2 = d * &y * &y;
        for x2 in [&dy2 + &four_norm, dy2 - &four_norm] {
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
    symrs_core::check_cancelled()?;
    *remaining = remaining.checked_sub(1).ok_or(AntError::ResourceLimit(
        "class group principality candidates",
    ))?;
    Ok(())
}
