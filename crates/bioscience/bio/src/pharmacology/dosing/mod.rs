//! Certified therapeutic windows and exact symbolic regimen optimization.

pub mod schedule;
pub mod window;

use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::high_precision::MAX_NUMERIC_RATIONAL_BITS;

fn normalized_rational(value: &BigRational) -> Option<BigRational> {
    let (numerator, denominator) = (value.numer(), value.denom());
    if denominator.is_zero() || numerator.bits().max(denominator.bits()) > MAX_NUMERIC_RATIONAL_BITS
    {
        return None;
    }
    Some(BigRational::new(numerator.clone(), denominator.clone()))
}
