//! Logarithmic naïve and Néron–Tate heights.

use num_bigint::{BigInt, BigUint};
use num_traits::{ToPrimitive, Zero};
use symrs_algebra::modular::number_theory::integer_gcd;
use symrs_core::check_cancelled;

use super::{RationalPoint, WeierstrassCurve, WeierstrassInvariants, enforce_coordinate_bits};
use crate::{AntError, Result};

/// Work limits for the canonical-height duplication limit.
#[derive(Clone, Copy, Debug)]
pub struct HeightLimits {
    doublings: u32,
    max_coordinate_bits: u64,
}

impl Default for HeightLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl HeightLimits {
    /// Approximate with six doublings by default, without a coordinate cutoff.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            doublings: 6,
            max_coordinate_bits: u64::MAX,
        }
    }

    #[must_use]
    pub const fn with_doublings(mut self, doublings: u32) -> Self {
        self.doublings = doublings;
        self
    }

    #[must_use]
    pub const fn with_max_coordinate_bits(mut self, bits: u64) -> Self {
        self.max_coordinate_bits = bits;
        self
    }
}

/// An approximation to the canonical height, normalized as `lim h(x(2ⁿP))/(2·4ⁿ)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanonicalHeightEstimate {
    pub value: f64,
    /// Upper bound for truncating the exact-real limit, excluding floating-point rounding.
    pub truncation_error_bound: f64,
}

impl WeierstrassCurve {
    /// Returns `ln(max(|numerator(x)|, denominator(x)))`; infinity has height zero.
    ///
    /// # Errors
    /// Returns an error if the point is off the curve.
    pub fn naive_height(&self, point: &RationalPoint) -> Result<f64> {
        self.validate_point(point)?;
        Ok(match point {
            RationalPoint::Infinity => 0.0,
            RationalPoint::Affine { x, .. } => log_height(x.numer(), x.denom()),
        })
    }

    /// Approximates the canonical height by exact projective x-coordinate doubling.
    ///
    /// # Errors
    /// Returns an error for an off-curve point, a zero doubling count,
    /// or excessive coordinate growth or floating-point underflow.
    pub fn canonical_height(
        &self,
        point: &RationalPoint,
        limits: HeightLimits,
    ) -> Result<CanonicalHeightEstimate> {
        if limits.doublings == 0 {
            return Err(AntError::InvalidInput(
                "canonical height requires a positive doubling count",
            ));
        }
        enforce_coordinate_bits(point, limits.max_coordinate_bits)?;
        self.validate_point(point)?;
        let RationalPoint::Affine { x, .. } = point else {
            return Ok(zero_height());
        };
        let (integral, scale) = self.integral_equation();
        let x = x * scale.pow(2);
        let d = Duplication::new(integral.invariants());
        let (mut x, mut z) = (x.numer().clone(), x.denom().clone());
        let mut scale = 1.0;
        for _ in 0..limits.doublings {
            check_cancelled()?;
            scale *= 0.25;
            if scale == 0.0 {
                return Err(AntError::ResourceLimit(
                    "canonical height scaling underflow",
                ));
            }
            check_projective_size(&x, &z, limits.max_coordinate_bits)?;
            (x, z) = d.double(&x, &z);
            if z.is_zero() {
                return Ok(zero_height());
            }
        }
        check_projective_size(&x, &z, limits.max_coordinate_bits)?;
        Ok(CanonicalHeightEstimate {
            value: 0.5 * scale * log_height(&x, &z),
            // The geometric tail is bounded by C/(6·4ⁿ); round the factor up.
            truncation_error_bound: (0.25 * d.height_difference_bound()? as f64 * scale).next_up(),
        })
    }
}

mod pairing;

struct Duplication<'a> {
    b2: &'a BigInt,
    b4: &'a BigInt,
    b6: &'a BigInt,
    b8: &'a BigInt,
}

impl<'a> Duplication<'a> {
    fn new(b: &'a WeierstrassInvariants) -> Self {
        Self {
            b2: b.b2.numer(),
            b4: b.b4.numer(),
            b6: b.b6.numer(),
            b8: b.b8.numer(),
        }
    }

    fn double(&self, x: &BigInt, z: &BigInt) -> (BigInt, BigInt) {
        let x2 = x.pow(2);
        let z2 = z.pow(2);
        let xz = x * z;
        let f = x2.pow(2) - self.b4 * xz.pow(2) - self.b6 * &xz * &z2 * 2_u32 - self.b8 * z2.pow(2);
        let g = 4_u32 * &x2 * &xz
            + self.b2 * xz.pow(2)
            + self.b4 * &xz * &z2 * 2_u32
            + self.b6 * z2.pow(2);
        let divisor = integer_gcd(&f, &g);
        (f / &divisor, g / divisor)
    }

    fn height_difference_bound(&self) -> Result<u64> {
        // For primitive (x,z), d=gcd(F,G) divides their homogeneous resultant R.
        // The Sylvester adjugate writes R*x^7 and R*z^7 as cubic combinations
        // of the two duplication forms F,G, with coefficients ≤ 7!*M^7.
        // Thus H^4/(8*7!*M^7) ≤ max(|F|,|G|)/d ≤ 5*M*H^4.
        let overflow = AntError::ResourceLimit("height bound size");
        let bits = [
            3,
            self.b2.bits(),
            self.b4
                .bits()
                .checked_add(1)
                .ok_or_else(|| overflow.clone())?,
            self.b6
                .bits()
                .checked_add(1)
                .ok_or_else(|| overflow.clone())?,
            self.b8.bits(),
        ]
        .into_iter()
        .max()
        .expect("nonempty coefficient bounds");
        bits.checked_mul(7)
            .and_then(|b| b.checked_add(16))
            .ok_or(overflow)
    }
}

fn zero_height() -> CanonicalHeightEstimate {
    CanonicalHeightEstimate {
        value: 0.0,
        truncation_error_bound: 0.0,
    }
}

fn check_projective_size(x: &BigInt, z: &BigInt, max_bits: u64) -> Result<()> {
    if x.bits().max(z.bits()) > max_bits {
        return Err(AntError::ResourceLimit("height coordinate size"));
    }
    Ok(())
}

fn log_height(x: &BigInt, z: &BigInt) -> f64 {
    let height: &BigUint = x.magnitude().max(z.magnitude());
    let shift = height.bits().saturating_sub(53);
    let mantissa = (height >> shift).to_f64().expect("53-bit integer fits f64");
    mantissa.ln() + (shift as f64) * std::f64::consts::LN_2
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elliptic::{CurveArithmeticLimits, rational};

    #[test]
    fn exact_zero_for_two_torsion_and_resource_limit() {
        let c = WeierstrassCurve::from_integers([0, 0, 0, -1, 0]).unwrap();
        let p = RationalPoint::Affine {
            x: rational(-1),
            y: rational(0),
        };
        assert_eq!(
            c.canonical_height(&p, HeightLimits::default()).unwrap(),
            zero_height()
        );
        assert!(matches!(
            c.canonical_height(&p, HeightLimits::default().with_doublings(0)),
            Err(AntError::InvalidInput(_))
        ));
    }

    #[test]
    fn large_doubling_request_can_finish_at_torsion() {
        let curve = WeierstrassCurve::from_integers([0, 0, 0, -1, 0]).unwrap();
        let point = RationalPoint::Affine {
            x: rational(1),
            y: rational(0),
        };
        let limits = HeightLimits::unbounded().with_doublings(u32::MAX);
        assert_eq!(
            curve.canonical_height(&point, limits).unwrap(),
            zero_height()
        );
    }

    #[test]
    fn positive_height_and_quadratic_scaling_on_37a1() {
        let c = WeierstrassCurve::from_integers([0, 0, 1, -1, 0]).unwrap();
        let p = RationalPoint::Affine {
            x: rational(0),
            y: rational(0),
        };
        let twice = c
            .multiply(&p, &2.into(), CurveArithmeticLimits::default())
            .unwrap();
        assert_eq!(c.naive_height(&p).unwrap(), 0.0);
        let h = c.canonical_height(&p, HeightLimits::default()).unwrap();
        let h2 = c.canonical_height(&twice, HeightLimits::default()).unwrap();
        assert!(h.value > h.truncation_error_bound);
        assert!(
            (h.value * 4.0 - h2.value).abs()
                <= 4.0 * h.truncation_error_bound + h2.truncation_error_bound
        );
        assert!((h.value - 0.025555704119985).abs() <= h.truncation_error_bound);
        assert!(matches!(
            c.canonical_height(&p, HeightLimits::default().with_max_coordinate_bits(4)),
            Err(AntError::ResourceLimit(_))
        ));
    }
}
