//! Root isolation and certified rounding for elliptic reports.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs_algebra::UniPolynomial;
use symrs_algebra::ball::RealBall;
use symrs_algebra::high_precision::{BinaryPrecision, HighPrecisionReal};
use symrs_algebra::rational::univariate_prs::{BracketError, try_refine_bracket};

use crate::{AntError, Result};

pub(super) fn isolated_root(
    polynomial: &UniPolynomial,
    mut lo: BigRational,
    mut hi: BigRational,
    precision: BinaryPrecision,
) -> Result<RealBall> {
    let ulp = BigRational::new(BigInt::one(), BigInt::one() << precision.bits());
    try_refine_bracket(polynomial, &mut lo, &mut hi, &ulp).map_err(|error| match error {
        BracketError::Cancelled(reason) => AntError::Cancelled(reason),
        BracketError::InvalidBracket | BracketError::NonPositiveWidth => {
            AntError::Arithmetic("invalid elliptic root bracket")
        }
    })?;
    Ok(RealBall::from_bounds(lo, hi, precision)?.rounded(precision))
}

// Elliptic reports carry four guard bits and include the final rounding displacement.
pub(super) fn reported_value(
    ball: &RealBall,
    working_bits: u32,
) -> Result<(HighPrecisionReal, BigRational)> {
    let bits = working_bits
        .checked_add(4)
        .ok_or(AntError::ResourceLimit("elliptic report precision"))?;
    let value = HighPrecisionReal::from_rational(ball.midpoint(), BinaryPrecision::new(bits)?)?;
    let error = ball.radius() + (value.to_rational() - ball.midpoint()).abs();
    Ok((value, error))
}
