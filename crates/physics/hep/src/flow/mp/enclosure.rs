//! Taylor precision policy and Frobenius pivot rules for the shared complex grid.

use std::ops::Deref;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::GaussianRational;
pub(super) use symrs_algebra::ball::ComplexGridBall as Ball;
use symrs_algebra::ball::{ComplexBall, ComplexGrid};

use super::{BinaryPrecision, Complex, FlowError, Real};
use crate::flow::frobenius::FrobeniusNumber;

/// Keep working guards separate from the requested tail accuracy.
pub(super) struct Grid {
    arithmetic: ComplexGrid,
    tolerance: BigInt,
}

impl Grid {
    pub(super) fn new(precision: BinaryPrecision) -> Result<Self, FlowError> {
        const GUARDS: u32 = 72;
        const TAIL_GUARDS: u32 = 8;
        let bits = precision
            .bits()
            .checked_add(GUARDS)
            .ok_or_else(|| FlowError::InvalidInput("Taylor grid precision overflow".into()))?;
        Ok(Self {
            arithmetic: ComplexGrid::new(bits),
            tolerance: BigInt::one() << (GUARDS - TAIL_GUARDS),
        })
    }

    pub(super) fn accepts_tail(&self, remainder: &[BigInt]) -> bool {
        remainder.iter().all(|bound| bound <= &self.tolerance)
    }

    pub(super) fn normalize(&self, left: &Ball, right: &Ball) -> Result<Ball, FlowError> {
        self.quotient(left, right).ok_or_else(|| {
            FlowError::Numerical(
                "cannot separate Taylor denominator from zero at working precision".into(),
            )
        })
    }

    pub(super) fn with_error(&self, value: &Complex, radius: &BigInt) -> Ball {
        let mut ball = self.point(value);
        ball.widen(radius);
        ball
    }

    pub(super) fn point(&self, value: &Complex) -> Ball {
        self.arithmetic.point(
            &value.real().to_rational(),
            &value.imaginary().to_rational(),
        )
    }

    pub(super) fn units(&self, value: &Real) -> BigInt {
        self.units_up(&value.to_rational())
    }

    pub(super) fn gaussian(&self, value: &GaussianRational) -> Ball {
        self.arithmetic
            .point(value.real_part(), value.imaginary_part())
    }

    pub(super) fn coefficient(&self, value: &BigRational, imaginary: bool) -> Ball {
        let zero = BigRational::zero();
        if imaginary {
            self.arithmetic.point(&zero, value)
        } else {
            self.arithmetic.point(value, &zero)
        }
    }

    pub(super) fn rectangle(
        &self,
        value: &Ball,
        precision: BinaryPrecision,
    ) -> Result<ComplexBall, FlowError> {
        Ok(self.arithmetic.rectangle(value, precision)?)
    }

    pub(super) fn output(
        &self,
        value: &Ball,
        precision: BinaryPrecision,
    ) -> Result<(Complex, Real), FlowError> {
        Ok(self.arithmetic.rounded(value, precision)?)
    }
}

impl Deref for Grid {
    type Target = ComplexGrid;

    fn deref(&self) -> &ComplexGrid {
        &self.arithmetic
    }
}

// A pivot is usable only when its whole enclosure excludes zero. Prefer
// large *lower* bounds; an uncertain midpoint must never mask a safe pivot.
impl FrobeniusNumber for Grid {
    type Scalar = Ball;

    fn zero(&self) -> Ball {
        Ball::default()
    }
    fn integer(&self, value: usize) -> Result<Ball, FlowError> {
        Ok(self.identity().scaled(value))
    }
    fn add(&self, left: &Ball, right: &Ball) -> Result<Ball, FlowError> {
        let mut sum = left.clone();
        sum.add(right);
        Ok(sum)
    }
    fn sub(&self, left: &Ball, right: &Ball) -> Result<Ball, FlowError> {
        let mut difference = right.clone();
        difference.negate();
        difference.add(left);
        Ok(difference)
    }
    fn mul(&self, left: &Ball, right: &Ball) -> Result<Ball, FlowError> {
        Ok(self.product(left, right))
    }
    fn div(&self, left: &Ball, right: &Ball) -> Result<Ball, FlowError> {
        self.normalize(left, right)
    }
    fn conj(&self, value: &Ball) -> Result<Ball, FlowError> {
        Ok(value.conjugate())
    }
    fn norm_cmp(&self, left: &Ball, right: &Ball) -> Result<std::cmp::Ordering, FlowError> {
        Ok(left.lower().cmp(&right.lower()))
    }
    fn vector_norm(&self, values: &[Ball]) -> Result<Ball, FlowError> {
        let mut bound = Ball::default();
        for value in values {
            symrs_core::check_cancelled()?;
            bound.widen(&value.norm());
        }
        Ok(bound)
    }
    fn negligible(&self, value: &Ball, _: &Ball) -> Result<bool, FlowError> {
        Ok(!value.lower().is_positive())
    }
    fn is_zero(&self, value: &Ball) -> bool {
        value.is_zero()
    }
    fn is_finite(&self, _: &Ball) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uncertain_taylor_pivots_keep_the_flow_error_contract() {
        let grid = Grid::new(BinaryPrecision::new(64).unwrap()).unwrap();
        let mut pivot = grid.identity();
        pivot.widen(&grid.integer_units(1));
        assert!(grid.negligible(&pivot, &grid.identity()).unwrap());
        assert!(
            matches!(grid.div(&grid.identity(), &pivot), Err(FlowError::Numerical(message)) if message == "cannot separate Taylor denominator from zero at working precision")
        );
    }
}
