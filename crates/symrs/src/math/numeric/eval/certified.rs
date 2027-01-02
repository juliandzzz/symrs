//! Refinement of certified point values for the numeric evaluators.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use symrs_algebra::ball::{self, BallSpecial, ComplexBall};

use super::super::special_eval::SpecialEvalError;
use super::NumericEvaluationError;
use crate::math::{
    BinaryPrecision, HighPrecisionComplex, HighPrecisionReal, MAX_BINARY_PRECISION_BITS,
};

/// Recompute from the original inputs, never from a previous midpoint.
pub(in crate::math::numeric) fn refine<T>(
    mut precision: BinaryPrecision,
    enclose: impl Fn(BinaryPrecision) -> ball::Result<ComplexBall>,
    accept: impl Fn(ComplexBall) -> Option<T>,
) -> ball::Result<T> {
    loop {
        symrs_core::check_cancelled()?;
        if let Some(result) = accept(enclose(precision)?) {
            return Ok(result);
        }
        if precision.bits() == MAX_BINARY_PRECISION_BITS {
            return Err(ball::Error::Limit("cannot certify the requested precision"));
        }
        precision = BinaryPrecision::new((precision.bits() * 2).min(MAX_BINARY_PRECISION_BITS))
            .expect("doubled precision stays within the backend range");
    }
}

/// Point evaluation for explicit binary precision and high-precision SSA registers.
pub(in crate::math::numeric) fn special_point(
    name: &str,
    head: BallSpecial,
    args: &[(BigRational, BigRational)],
    precision: BinaryPrecision,
) -> Result<HighPrecisionComplex, NumericEvaluationError> {
    let work = BinaryPrecision::new((precision.bits() + 16).min(MAX_BINARY_PRECISION_BITS))?;
    let tolerance = BigRational::new(BigInt::one(), BigInt::one() << (precision.bits() + 2));
    let value = refine(
        work,
        |p| {
            let points = args
                .iter()
                .map(|(x, y)| ComplexBall::from_rationals(x, y, p))
                .collect::<Vec<_>>();
            head.evaluate(&points)
        },
        |z| (z.real().radius() <= &tolerance && z.imaginary().radius() <= &tolerance).then_some(z),
    )
    .map_err(|error| {
        let source = match error {
            ball::Error::Cancelled(e) => return NumericEvaluationError::Cancelled(e),
            ball::Error::Domain(_)
                if matches!(
                    head,
                    BallSpecial::Gamma | BallSpecial::LogGamma | BallSpecial::Zeta
                ) =>
            {
                SpecialEvalError::Pole
            }
            ball::Error::Domain(_) => SpecialEvalError::Domain,
            _ => SpecialEvalError::NoConvergence,
        };
        NumericEvaluationError::SpecialFunction {
            function: name.to_owned(),
            source,
        }
    })?;
    Ok(HighPrecisionComplex::new(
        HighPrecisionReal::from_rational(value.real().midpoint(), precision)?,
        HighPrecisionReal::from_rational(value.imaginary().midpoint(), precision)?,
    )?)
}
