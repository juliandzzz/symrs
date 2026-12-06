//! Exact Weierstrass arithmetic and arithmetic invariants over the rationals.

mod descent;
mod enclosure;
pub mod functions;
mod height;
pub mod l_function;
mod model;
pub mod mordell_weil;
mod point_count;
mod reduction;
pub mod schoof;
mod torsion;

pub use descent::{
    DescentClass, DescentClassStatus, DescentObstruction, TwoIsogenyDescent,
    TwoIsogenyDescentLimits,
};

pub use height::{CanonicalHeightEstimate, HeightLimits};
pub use model::MinimalModel;
pub use point_count::PointCountLimits;
pub use reduction::{KodairaSymbol, LocalReduction};
pub use torsion::{TorsionLimits, TorsionSubgroup};

use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::modular::number_theory::integer_gcd;

use crate::{AntError, Result};

mod sealed {
    use super::WeierstrassCurve;

    pub trait Curve {
        fn as_curve(&self) -> &WeierstrassCurve;
    }

    impl Curve for WeierstrassCurve {
        fn as_curve(&self) -> &WeierstrassCurve {
            self
        }
    }
}

/// A nonsingular curve `y² + a₁xy + a₃y = x³ + a₂x² + a₄x + a₆` over Q.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeierstrassCurve {
    coefficients: [BigRational; 5],
    invariants: WeierstrassInvariants,
}

/// Invariants of the supplied Weierstrass equation, not necessarily a minimal one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeierstrassInvariants {
    pub b2: BigRational,
    pub b4: BigRational,
    pub b6: BigRational,
    pub b8: BigRational,
    pub c4: BigRational,
    pub c6: BigRational,
    pub discriminant: BigRational,
}

/// Rational coordinates in lowest terms with positive denominators.
/// Group operations also check membership in the specific curve.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RationalPoint {
    Infinity,
    Affine { x: BigRational, y: BigRational },
}

/// Resource limit on affine coordinate growth during scalar multiplication.
#[derive(Clone, Copy, Debug)]
pub struct CurveArithmeticLimits {
    max_coordinate_bits: u64,
}

impl Default for CurveArithmeticLimits {
    fn default() -> Self {
        Self {
            max_coordinate_bits: 16_384,
        }
    }
}

impl CurveArithmeticLimits {
    #[must_use]
    pub const fn with_max_coordinate_bits(mut self, bits: u64) -> Self {
        self.max_coordinate_bits = bits;
        self
    }
}

impl WeierstrassCurve {
    /// Constructs a curve from coefficients `[a₁, a₂, a₃, a₄, a₆]`.
    ///
    /// # Errors
    /// Returns an error for a zero denominator or a singular equation.
    pub fn new(coefficients: [BigRational; 5]) -> Result<Self> {
        if coefficients.iter().any(|a| a.denom().is_zero()) {
            return Err(AntError::InvalidInput(
                "zero denominator in Weierstrass coefficient",
            ));
        }
        let curve = Self::from_normalized(coefficients.map(|a| a.reduced()));
        if curve.invariants.discriminant.is_zero() {
            return Err(AntError::InvalidInput("singular Weierstrass equation"));
        }
        Ok(curve)
    }

    /// Constructs a curve with integer coefficients `[a₁, a₂, a₃, a₄, a₆]`.
    ///
    /// # Errors
    /// Returns an error if the equation is singular.
    pub fn from_integers(coefficients: [i64; 5]) -> Result<Self> {
        Self::new(coefficients.map(rational))
    }

    fn from_normalized(coefficients: [BigRational; 5]) -> Self {
        let invariants = WeierstrassInvariants::from_coefficients(&coefficients);
        Self {
            coefficients,
            invariants,
        }
    }

    pub const fn coefficients(&self) -> &[BigRational; 5] {
        &self.coefficients
    }

    pub const fn invariants(&self) -> &WeierstrassInvariants {
        &self.invariants
    }

    #[must_use]
    pub fn j_invariant(&self) -> BigRational {
        self.invariants.c4.pow(3) / &self.invariants.discriminant
    }

    #[must_use]
    pub fn contains(&self, point: &RationalPoint) -> bool {
        point.has_canonical_coordinates() && self.contains_normalized(point)
    }

    /// Returns the group inverse.
    ///
    /// # Errors
    /// Returns an error if the point is off the curve.
    pub fn negate(&self, point: &RationalPoint) -> Result<RationalPoint> {
        self.validate_point(point)?;
        Ok(self.negate_point(point))
    }

    /// Returns the group sum.
    ///
    /// # Errors
    /// Returns an error if either point is off the curve.
    pub fn add(&self, left: &RationalPoint, right: &RationalPoint) -> Result<RationalPoint> {
        self.validate_point(left)?;
        self.validate_point(right)?;
        Ok(self.add_points(left, right))
    }

    /// Multiplies a point by a signed integer using binary double-and-add.
    ///
    /// # Errors
    /// Returns an error for an off-curve point or excessive coordinate growth.
    pub fn multiply(
        &self,
        point: &RationalPoint,
        scalar: &BigInt,
        limits: CurveArithmeticLimits,
    ) -> Result<RationalPoint> {
        enforce_coordinate_bits(point, limits.max_coordinate_bits)?;
        self.validate_point(point)?;
        let mut result = RationalPoint::Infinity;
        let mut addend = if scalar.sign() == Sign::Minus {
            self.negate_point(point)
        } else {
            point.clone()
        };
        enforce_coordinate_bits(&addend, limits.max_coordinate_bits)?;
        let magnitude = scalar.magnitude();
        for i in 0..magnitude.bits() {
            if magnitude.bit(i) {
                result = self.add_points(&result, &addend);
                enforce_coordinate_bits(&result, limits.max_coordinate_bits)?;
            }
            if i + 1 < magnitude.bits() {
                addend = self.add_points(&addend, &addend);
                enforce_coordinate_bits(&addend, limits.max_coordinate_bits)?;
            }
        }
        Ok(result)
    }

    fn contains_normalized(&self, point: &RationalPoint) -> bool {
        let RationalPoint::Affine { x, y } = point else {
            return true;
        };
        let [a1, a2, a3, a4, a6] = &self.coefficients;
        (y + a1 * x + a3) * y == ((x + a2) * x + a4) * x + a6
    }

    fn validate_point(&self, point: &RationalPoint) -> Result<()> {
        if !self.contains(point) {
            return Err(AntError::InvalidInput("point is off the Weierstrass curve"));
        }
        Ok(())
    }

    fn negate_point(&self, point: &RationalPoint) -> RationalPoint {
        match point {
            RationalPoint::Infinity => RationalPoint::Infinity,
            RationalPoint::Affine { x, y } => RationalPoint::Affine {
                x: x.clone(),
                y: -(y + &self.coefficients[0] * x + &self.coefficients[2]),
            },
        }
    }

    fn add_points(&self, left: &RationalPoint, right: &RationalPoint) -> RationalPoint {
        let RationalPoint::Affine { x: x1, y: y1 } = left else {
            return right.clone();
        };
        let RationalPoint::Affine { x: x2, y: y2 } = right else {
            return left.clone();
        };
        let [a1, a2, a3, a4, _] = &self.coefficients;
        let slope = if x1 != x2 {
            (y2 - y1) / (x2 - x1)
        } else {
            let denominator = y1 * BigInt::from(2) + a1 * x1 + a3;
            if y1 != y2 || denominator.is_zero() {
                return RationalPoint::Infinity;
            }
            ((x1 * BigInt::from(3) + a2 * BigInt::from(2)) * x1 + a4 - a1 * y1) / denominator
        };
        let x = &slope * (&slope + a1) - a2 - x1 - x2;
        let y = &slope * (x1 - &x) - y1 - a1 * &x - a3;
        RationalPoint::Affine { x, y }
    }
}

impl RationalPoint {
    fn has_canonical_coordinates(&self) -> bool {
        match self {
            Self::Infinity => true,
            Self::Affine { x, y } => is_canonical(x) && is_canonical(y),
        }
    }
}

impl WeierstrassInvariants {
    fn from_coefficients(coefficients: &[BigRational; 5]) -> Self {
        let [a1, a2, a3, a4, a6] = coefficients;
        let b2 = a1.pow(2) + a2 * BigInt::from(4);
        let b4 = a1 * a3 + a4 * BigInt::from(2);
        let b6 = a3.pow(2) + a6 * BigInt::from(4);
        let b8 = &b2 * a6 + a2 * a3.pow(2) - a1 * a3 * a4 - a4.pow(2);
        let c4 = b2.pow(2) - &b4 * BigInt::from(24);
        let c6 = -b2.pow(3) + &b2 * &b4 * BigInt::from(36) - &b6 * BigInt::from(216);
        let discriminant =
            -b2.pow(2) * &b8 - b4.pow(3) * BigInt::from(8) - b6.pow(2) * BigInt::from(27)
                + &b2 * &b4 * &b6 * BigInt::from(9);
        Self {
            b2,
            b4,
            b6,
            b8,
            c4,
            c6,
            discriminant,
        }
    }
}

fn enforce_coordinate_bits(point: &RationalPoint, max_bits: u64) -> Result<()> {
    if let RationalPoint::Affine { x, y } = point
        && coordinate_bits(x).max(coordinate_bits(y)) > max_bits
    {
        return Err(AntError::ResourceLimit("rational point coordinate size"));
    }
    Ok(())
}

fn is_canonical(value: &BigRational) -> bool {
    use num_traits::One;
    value.denom().sign() == Sign::Plus && integer_gcd(value.numer(), value.denom()).is_one()
}

fn coordinate_bits(value: &BigRational) -> u64 {
    value.numer().bits().max(value.denom().bits())
}

fn rational(n: i64) -> BigRational {
    BigRational::from_integer(BigInt::from(n))
}

fn reduce_integer(field: symrs_algebra::modular::Zp64, value: &BigInt) -> u64 {
    use num_traits::ToPrimitive;
    let prime = field.characteristic();
    let residue = (value.magnitude() % prime)
        .to_u64()
        .expect("residue fits field");
    if value.sign() == Sign::Minus {
        field.neg(residue)
    } else {
        residue
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_coefficients_and_rejects_malformed_rationals() {
        let mut coefficients = [0, 0, 0, -1, 0].map(rational);
        coefficients[3] = BigRational::new_raw(2.into(), (-2).into());
        let curve = WeierstrassCurve::new(coefficients.clone()).unwrap();
        assert_eq!(curve.coefficients()[3], rational(-1));
        coefficients[3] = BigRational::new_raw(2.into(), 0.into());
        assert!(matches!(
            WeierstrassCurve::new(coefficients),
            Err(AntError::InvalidInput(_))
        ));
        let point = RationalPoint::Affine {
            x: BigRational::new_raw(1.into(), 0.into()),
            y: rational(0),
        };
        assert!(matches!(
            curve.negate(&point),
            Err(AntError::InvalidInput(_))
        ));
        assert!(matches!(
            MinimalModel::new(&curve).unwrap().to_minimal(&point),
            Err(AntError::InvalidInput(_))
        ));
    }

    #[test]
    fn group_law_on_11a1() {
        let e = WeierstrassCurve::from_integers([0, -1, 1, -10, -20]).unwrap();
        let p = RationalPoint::Affine {
            x: rational(5),
            y: rational(5),
        };
        let q = RationalPoint::Affine {
            x: rational(16),
            y: rational(-61),
        };
        assert_eq!(e.add(&p, &p).unwrap(), q);
        assert_eq!(
            e.add(&p, &e.negate(&p).unwrap()).unwrap(),
            RationalPoint::Infinity
        );
        assert_eq!(
            e.multiply(&p, &5.into(), CurveArithmeticLimits::default())
                .unwrap(),
            RationalPoint::Infinity
        );
        assert_eq!(
            e.multiply(&p, &(-3).into(), CurveArithmeticLimits::default())
                .unwrap(),
            q
        );
        assert_eq!(e.invariants().discriminant, rational(-161_051));
        assert_eq!(e.invariants().c4, rational(496));
        assert_eq!(e.invariants().c6, rational(20_008));
        assert_eq!(e.j_invariant(), rational(496).pow(3) / rational(-161_051));
    }

    #[test]
    fn singular_equations_off_curve_points_and_coordinate_limits_are_rejected() {
        assert!(matches!(
            WeierstrassCurve::from_integers([0; 5]),
            Err(AntError::InvalidInput(_))
        ));
        let e = WeierstrassCurve::from_integers([0, 0, 0, -1, 0]).unwrap();
        let off_curve = RationalPoint::Affine {
            x: rational(0),
            y: rational(1),
        };
        assert!(matches!(
            e.add(&off_curve, &RationalPoint::Infinity),
            Err(AntError::InvalidInput(_))
        ));
        let p = RationalPoint::Affine {
            x: rational(1),
            y: rational(0),
        };
        assert!(matches!(
            e.multiply(
                &p,
                &2.into(),
                CurveArithmeticLimits::default().with_max_coordinate_bits(0)
            ),
            Err(AntError::ResourceLimit(_))
        ));
        assert_eq!(e.add(&p, &p).unwrap(), RationalPoint::Infinity);
    }
}
