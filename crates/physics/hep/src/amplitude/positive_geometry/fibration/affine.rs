//! Exact recursive intersection pairing for a moving two-pole beta fiber.

use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::RationalFunction;

use super::super::{
    LogarithmicTwist, PositiveGeometryError, RationalOneForm, product_twisted_intersection,
};

/// A two-dimensional logarithmic twist with fiber poles `left(x)` and `right(x)`.
/// Moving poles are affine in x, and each form is expressed in base x and the
/// normalized fiber `t=(y-left(x))/(right(x)-left(x))`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AffineBetaFibration {
    base: LogarithmicTwist,
    fiber: LogarithmicTwist,
    left: [BigRational; 2],
    gap: [BigRational; 2],
}

impl AffineBetaFibration {
    /// Pole arrays are `[constant, slope]`. The moving-pole collision contributes
    /// its own logarithmic residue, the sum of the two fiber residues, on the base.
    pub fn new(
        base: LogarithmicTwist,
        left: [BigRational; 2],
        right: [BigRational; 2],
        residues: [BigRational; 2],
    ) -> Result<Self, PositiveGeometryError> {
        let gap = std::array::from_fn(|i| &right[i] - &left[i]);
        let base = if gap[1].is_zero() {
            if gap[0].is_zero() {
                return Err(PositiveGeometryError::TwistedPoles);
            }
            base
        } else {
            base.add_log_pole(-&gap[0] / &gap[1], &residues[0] + &residues[1])?
        };
        let [a, b] = residues;
        let fiber = LogarithmicTwist::new([
            (BigRational::zero(), a),
            (BigRational::from_integer(1.into()), b),
        ])?;
        Ok(Self {
            base,
            fiber,
            left,
            gap,
        })
    }

    pub fn fiber_coordinate(
        &self,
        x: &RationalFunction,
        y: &RationalFunction,
    ) -> Result<RationalFunction, PositiveGeometryError> {
        let affine = |[constant, slope]: &[BigRational; 2]| -> Result<_, PositiveGeometryError> {
            Ok(RationalFunction::from(constant.clone())
                .add(&RationalFunction::from(slope.clone()).mul(x)?)?)
        };
        Ok(y.sub(&affine(&self.left)?)?.div(&affine(&self.gap)?)?)
    }

    /// Pairs sums of products of base forms and normalized fiber forms.
    pub fn intersection(
        &self,
        left: &[(&RationalOneForm, &RationalOneForm)],
        right: &[(&RationalOneForm, &RationalOneForm)],
    ) -> Result<BigRational, PositiveGeometryError> {
        product_twisted_intersection(&self.base, &self.fiber, left, right)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_algebra::rational::univariate::UniPolynomial;

    fn q(a: i64, b: i64) -> BigRational {
        BigRational::new(a.into(), b.into())
    }

    #[test]
    fn moving_poles_supply_a_collision_residue_in_the_base_intersection() {
        let base = LogarithmicTwist::new([(q(0, 1), q(1, 7)), (q(1, 1), q(1, 5))]).unwrap();
        let tower = AffineBetaFibration::new(
            base,
            [q(0, 1), q(0, 1)],
            [q(-2, 1), q(1, 1)],
            [q(1, 2), q(1, 3)],
        )
        .unwrap();
        let x = UniPolynomial::monomial(1, q(1, 1));
        let dx =
            RationalOneForm::new(UniPolynomial::constant(q(2, 1)), x.mul(&x.shift(-2))).unwrap();
        let dt = RationalOneForm::new(UniPolynomial::one(), x.mul(&x.shift(-1))).unwrap();
        assert_eq!(
            tower.intersection(&[(&dx, &dt)], &[(&dx, &dt)]).unwrap(),
            q(41, 1)
        );
        assert_eq!(
            tower
                .fiber_coordinate(
                    &RationalFunction::from(q(4, 1)),
                    &RationalFunction::from(q(1, 1))
                )
                .unwrap(),
            RationalFunction::from(q(1, 2))
        );
    }
}
