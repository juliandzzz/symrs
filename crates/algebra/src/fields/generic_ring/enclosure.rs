//! Certified predicates over independent real and complex enclosures.

use std::cmp::Ordering;

use num_traits::Zero;

use super::{
    AlgebraError, AlgebraResult, CanIsoFromTo, OrderedRing, RealEmbedding, RingBase, TruthValue,
};
use crate::{
    ball::{self, ComplexBall, RealBall},
    high_precision::BinaryPrecision,
};

/// Real enclosures. Constants use the selected precision; binary operations
/// use the higher operand precision, as in [`RealBall`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RealBallRing(BinaryPrecision);

/// Rectangular enclosures with the same precision contract as [`RealBallRing`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ComplexBallRing(BinaryPrecision);

macro_rules! enclosure_ring {
    ($ring:ident, $ball:ident, $equal:ident, $exact_zero:ident, $map:expr) => {
        impl $ring {
            #[must_use]
            pub const fn new(precision: BinaryPrecision) -> Self {
                Self(precision)
            }

            #[must_use]
            pub const fn precision(self) -> BinaryPrecision {
                self.0
            }
        }

        impl RingBase for $ring {
            type Element = $ball;

            fn map_i64(&self, n: i64) -> $ball {
                $map(RealBall::from_integer(n, self.0))
            }

            fn zero(&self) -> $ball {
                $ball::zero(self.0)
            }
            fn one(&self) -> $ball {
                $ball::one(self.0)
            }
            fn add(&self, x: &$ball, y: &$ball) -> $ball {
                x.add(y)
            }
            fn sub(&self, x: &$ball, y: &$ball) -> $ball {
                x.sub(y)
            }
            fn mul(&self, x: &$ball, y: &$ball) -> $ball {
                x.mul(y)
            }
            fn neg(&self, x: &$ball) -> $ball {
                x.neg()
            }

            fn eq(&self, x: &$ball, y: &$ball) -> TruthValue {
                $equal(x, y)
            }

            fn is_zero(&self, x: &$ball) -> TruthValue {
                if x.$exact_zero() {
                    TruthValue::True
                } else if x.contains_zero() {
                    TruthValue::Unknown
                } else {
                    TruthValue::False
                }
            }

            fn try_div(&self, x: &$ball, y: &$ball) -> AlgebraResult<$ball> {
                x.div(y)
                    .map_err(|error| division_error(error, y.$exact_zero()))
            }

            fn try_inv(&self, x: &$ball) -> AlgebraResult<$ball> {
                x.recip()
                    .map_err(|error| division_error(error, x.$exact_zero()))
            }
        }

        impl CanIsoFromTo<Self> for $ring {
            fn try_iso_from(&self, source: &Self, value: &$ball) -> AlgebraResult<$ball> {
                if self != source {
                    return Err(AlgebraError::Domain("different enclosure precisions"));
                }
                Ok(value.clone())
            }

            fn try_iso_to(&self, target: &Self, x: &$ball) -> AlgebraResult<$ball> {
                target.try_iso_from(self, x)
            }
        }
    };
}

enclosure_ring!(
    RealBallRing,
    RealBall,
    real_equal,
    is_exact_zero,
    std::convert::identity
);
enclosure_ring!(
    ComplexBallRing,
    ComplexBall,
    complex_equal,
    is_zero,
    ComplexBall::from_real
);

impl OrderedRing for RealBallRing {
    fn try_cmp(&self, x: &RealBall, y: &RealBall) -> AlgebraResult<Ordering> {
        compare(x, y)
    }
}

impl RealEmbedding for RealBallRing {
    fn embed_real(&self, x: &RealBall, precision: BinaryPrecision) -> AlgebraResult<RealBall> {
        RealBall::from_midpoint_radius(x.midpoint().clone(), x.radius().clone(), precision)
            .map_err(|_| AlgebraError::Unable("invalid real enclosure"))
    }
}

fn real_equal(x: &RealBall, y: &RealBall) -> TruthValue {
    compare(x, y).map_or(TruthValue::Unknown, |order| order.is_eq().into())
}

fn compare(x: &RealBall, y: &RealBall) -> AlgebraResult<Ordering> {
    if (x.radius().is_zero() && y.radius().is_zero()) || x.disjoint(y) {
        return Ok(x.midpoint().cmp(y.midpoint()));
    }
    Err(AlgebraError::Unable("overlapping real intervals"))
}

fn complex_equal(x: &ComplexBall, y: &ComplexBall) -> TruthValue {
    real_equal(x.real(), y.real()).and(real_equal(x.imaginary(), y.imaginary()))
}

// At the set level the ball API rejects a denominator containing zero. At
// the element level only the singleton {0} proves a mathematical domain error.
fn division_error(error: ball::Error, exact_zero: bool) -> AlgebraError {
    match error {
        ball::Error::Cancelled(e) => AlgebraError::Cancelled(e),
        ball::Error::Domain(_) if exact_zero => AlgebraError::Domain("division by zero"),
        _ => AlgebraError::Unable("could not certify enclosure division"),
    }
}
