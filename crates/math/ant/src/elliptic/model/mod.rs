//! Integral models and exact changes of coordinates.

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs_algebra::modular::Zp64;
use symrs_algebra::modular::number_theory::{integer_gcd, integer_lcm};
use symrs_algebra::ntheory::factor_int;

use super::{RationalPoint, WeierstrassCurve, WeierstrassInvariants, rational};
use crate::{AntError, Result};

/// A global minimal integral equation and its isomorphism to the input equation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MinimalModel {
    curve: WeierstrassCurve,
    change: WeierstrassChange,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct WeierstrassChange {
    u: BigRational,
    r: BigRational,
    s: BigRational,
    t: BigRational,
}

impl MinimalModel {
    /// Returns a global minimal integral equation, preserving its isomorphism over Q.
    ///
    /// # Errors
    /// Returns a resource-limit error if the cofactor coprime to 6 of
    /// `gcd(c₄, c₆, Δ)` of the denominator-cleared equation exceeds `u64`.
    pub fn new(input: &WeierstrassCurve) -> Result<Self> {
        let (mut curve, denominator) = input.integral_equation();
        let WeierstrassInvariants {
            c4,
            c6,
            discriminant,
            ..
        } = curve.invariants();
        let candidates = integer_gcd(&integer_gcd(c4.numer(), c6.numer()), discriminant.numer());
        let factors = word_cofactor_factors(candidates.magnitude().clone())?;
        let mut u = BigRational::new(BigInt::one(), denominator);
        for (p, exponent) in factors {
            if exponent < 4 {
                continue;
            }
            u *= curve.minimize_at(p);
        }
        let change = WeierstrassChange::between(
            input.coefficients(),
            curve.coefficients(),
            &input.invariants().b2,
            &curve.invariants().b2,
            u,
        );
        Ok(Self { curve, change })
    }

    pub const fn curve(&self) -> &WeierstrassCurve {
        &self.curve
    }

    /// Maps coordinates from the input equation to the minimal equation.
    ///
    /// # Errors
    /// Returns an error if the supplied coordinates are off the input equation.
    pub fn to_minimal(&self, point: &RationalPoint) -> Result<RationalPoint> {
        if !point.has_canonical_coordinates() {
            return Err(AntError::InvalidInput(
                "noncanonical rational point coordinates",
            ));
        }
        let point = self.change.to_new(point);
        if !self.curve.contains_normalized(&point) {
            return Err(AntError::InvalidInput("point is off the Weierstrass curve"));
        }
        Ok(point)
    }

    /// Maps coordinates from the minimal equation back to the input equation.
    ///
    /// # Errors
    /// Returns an error if the supplied coordinates are off the minimal equation.
    pub fn from_minimal(&self, point: &RationalPoint) -> Result<RationalPoint> {
        self.curve.validate_point(point)?;
        Ok(self.change.to_old(point))
    }
}

impl WeierstrassCurve {
    pub(super) fn minimal_at(&self, field: Zp64) -> Self {
        let (mut curve, _) = self.integral_equation();
        curve.minimize_at(field.characteristic());
        curve
    }

    pub(super) fn integral_equation(&self) -> (Self, BigInt) {
        let denominator = self
            .coefficients()
            .iter()
            .fold(BigInt::one(), |acc, a| integer_lcm(&acc, a.denom()));
        if denominator.is_one() {
            return (self.clone(), denominator);
        }
        let coefficients = [1_u32, 2, 3, 4, 6].map(|weight| denominator.pow(weight));
        let scaled = std::array::from_fn(|i| &self.coefficients[i] * &coefficients[i]);
        (Self::from_normalized(scaled), denominator)
    }

    fn minimize_at(&mut self, p: u64) -> BigInt {
        let p = BigInt::from(p);
        let p4 = p.pow(4);
        let p6 = p.pow(6);
        let p12 = &p6 * &p6;
        let mut u = BigInt::one();
        while (self.invariants.discriminant.numer() % &p12).is_zero()
            && (self.invariants.c4.numer() % &p4).is_zero()
            && (self.invariants.c6.numer() % &p6).is_zero()
        {
            // At 2 and 3, the scaled invariants need not admit integral coefficients.
            let c4 = self.invariants.c4.numer() / &p4;
            let c6 = self.invariants.c6.numer() / &p6;
            let Some(coefficients) = coefficients_from_integral_invariants(&c4, &c6) else {
                break;
            };
            *self = Self::from_normalized(coefficients);
            u *= &p;
        }
        u
    }
}

impl WeierstrassChange {
    // Convention: x_old = u² x_new + r, y_old = u³ y_new + u² s x_new + t.
    pub(super) fn between(
        old: &[BigRational; 5],
        new: &[BigRational; 5],
        old_b2: &BigRational,
        new_b2: &BigRational,
        u: BigRational,
    ) -> Self {
        let [old_a1, _, old_a3, ..] = old;
        let [new_a1, _, new_a3, ..] = new;
        let r = (u.pow(2) * new_b2 - old_b2) / BigInt::from(12);
        let s = (&u * new_a1 - old_a1) / BigInt::from(2);
        let t = (u.pow(3) * new_a3 - old_a3 - &r * old_a1) / BigInt::from(2);
        Self { u, r, s, t }
    }

    pub(super) fn to_new(&self, point: &RationalPoint) -> RationalPoint {
        match point {
            RationalPoint::Infinity => RationalPoint::Infinity,
            RationalPoint::Affine { x, y } => {
                let x_offset = x - &self.r;
                RationalPoint::Affine {
                    x: &x_offset / self.u.pow(2),
                    y: (y - &self.s * x_offset - &self.t) / self.u.pow(3),
                }
            }
        }
    }

    pub(super) fn to_old(&self, point: &RationalPoint) -> RationalPoint {
        match point {
            RationalPoint::Infinity => RationalPoint::Infinity,
            RationalPoint::Affine { x, y } => {
                let x_offset = self.u.pow(2) * x;
                RationalPoint::Affine {
                    x: &x_offset + &self.r,
                    y: self.u.pow(3) * y + &self.s * x_offset + &self.t,
                }
            }
        }
    }
}

fn coefficients_from_integral_invariants(c4: &BigInt, c6: &BigInt) -> Option<[BigRational; 5]> {
    // Integral changes put a₁,a₃ in {0,1} and a₂ in {-1,0,1}.
    for a1 in 0_i64..=1 {
        for a2 in -1_i64..=1 {
            let b2 = BigInt::from(a1 + 4 * a2);
            let b4_num = b2.pow(2) - c4;
            if !(&b4_num % 24_u32).is_zero() {
                continue;
            }
            let b4 = b4_num / 24_u32;
            let b6_num = -b2.pow(3) + b2 * &b4 * 36_u32 - c6;
            if !(&b6_num % 216_u32).is_zero() {
                continue;
            }
            let b6 = b6_num / 216_u32;
            let a3 = i64::from(b6.bit(0));
            let a4_num = b4 - a1 * a3;
            let a6_num = b6 - a3;
            if a4_num.bit(0) || a6_num.bit(0) || a6_num.bit(1) {
                continue;
            }
            return Some([
                rational(a1),
                rational(a2),
                rational(a3),
                BigRational::from_integer(a4_num / 2_u32),
                BigRational::from_integer(a6_num / 4_u32),
            ]);
        }
    }
    None
}

// These two primes can be inflated by the conversion to short Weierstrass form.
pub(super) fn word_cofactor_factors(mut n: BigUint) -> Result<Vec<(u64, u64)>> {
    let mut factors = Vec::new();
    for p in [2_u64, 3] {
        let mut exponent = 0;
        while (&n % p).is_zero() {
            n /= p;
            exponent += 1;
        }
        if exponent > 0 {
            factors.push((p, exponent));
        }
    }
    if n.bits() > u64::BITS.into() {
        return Err(AntError::ResourceLimit(
            "factorization cofactor exceeds 64 bits",
        ));
    }
    factors.extend(factor_int(&n).into_iter().map(|(p, e)| {
        (
            p.to_u64()
                .expect("factors fit in the integer being factored"),
            u64::from(e),
        )
    }));
    Ok(factors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transforms_a_translated_scaled_equation() {
        let curve = WeierstrassCurve::from_integers([-2, -62, 355, -23_215, -2_259_882]).unwrap();
        let model = MinimalModel::new(&curve).unwrap();
        assert_eq!(
            model.curve(),
            &WeierstrassCurve::from_integers([0, -1, 1, -10, -20]).unwrap()
        );
        let original = RationalPoint::Affine {
            x: rational(249),
            y: rational(1958),
        };
        let minimal = RationalPoint::Affine {
            x: rational(5),
            y: rational(5),
        };
        assert!(curve.contains(&original));
        assert_eq!(model.to_minimal(&original).unwrap(), minimal);
        assert_eq!(model.from_minimal(&minimal).unwrap(), original);
    }

    #[test]
    fn local_integrality_at_two_is_stricter_than_invariant_divisibility() {
        let curve = WeierstrassCurve::from_integers([0, 0, 0, -40, -96]).unwrap();
        let at_two = curve.minimal_at(Zp64::new(2).unwrap());
        assert_eq!(curve.invariants().discriminant, rational(114_688));
        assert_eq!(at_two, curve);
    }

    #[test]
    fn removes_denominators_and_nonminimal_scaling() {
        let original = WeierstrassCurve::from_integers([0, -1, 1, -10, -20]).unwrap();
        let scale = rational(14) / rational(3);
        let weights = [1, 2, 3, 4, 6];
        let coefficients =
            std::array::from_fn(|i| &original.coefficients()[i] * scale.pow(weights[i]));
        let input = WeierstrassCurve::new(coefficients).unwrap();
        let model = MinimalModel::new(&input).unwrap();
        assert_eq!(model.curve(), &original);
        let p = RationalPoint::Affine {
            x: rational(5),
            y: rational(5),
        };
        let expanded = RationalPoint::Affine {
            x: rational(5) * scale.pow(2),
            y: rational(5) * scale.pow(3),
        };
        assert_eq!(model.to_minimal(&expanded).unwrap(), p);
        assert_eq!(model.from_minimal(&p).unwrap(), expanded);
        assert!(
            input
                .minimal_at(Zp64::new(2).unwrap())
                .invariants()
                .discriminant
                .numer()
                .bit(0)
        );
    }
}
