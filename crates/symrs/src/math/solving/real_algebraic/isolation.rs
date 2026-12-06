//! Sturm sequences, root counts, and interval refinement for certified isolation.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};

use super::univariate::{AlgebraicContext, UniPoly};
use super::{RationalInterval, RealAlgebraicError, RealAlgebraicResource};

pub(super) fn sturm_sequence(
    polynomial: &UniPoly,
    context: &mut AlgebraicContext,
) -> Result<Vec<UniPoly>, RealAlgebraicError> {
    let polynomial = polynomial.monic(context)?;
    let derivative = polynomial
        .derivative(context)?
        .positive_normalized(context)?;
    let mut sequence = vec![polynomial, derivative];
    loop {
        let previous = sequence.len() - 2;
        let last = sequence.len() - 1;
        let (_, remainder) = sequence[previous].divide_remainder(&sequence[last], context)?;
        if remainder.is_zero() {
            break;
        }
        let next = remainder.negate(context)?.positive_normalized(context)?;
        sequence.push(next);
    }
    Ok(sequence)
}

fn sign_variations_at(
    sequence: &[UniPoly],
    point: &BigRational,
    context: &mut AlgebraicContext,
) -> Result<usize, RealAlgebraicError> {
    let mut previous = None;
    let mut variations = 0;
    for polynomial in sequence {
        let value = polynomial.evaluate(point, context)?;
        let sign = value.cmp(&BigRational::zero());
        if sign == Ordering::Equal {
            continue;
        }
        if previous.is_some_and(|old| old != sign) {
            variations += 1;
        }
        previous = Some(sign);
    }
    Ok(variations)
}

pub(super) fn roots_in_interval(
    polynomial: &UniPoly,
    sturm: &[UniPoly],
    lower: &BigRational,
    upper: &BigRational,
    context: &mut AlgebraicContext,
) -> Result<usize, RealAlgebraicError> {
    if lower >= upper
        || polynomial.evaluate(lower, context)?.is_zero()
        || polynomial.evaluate(upper, context)?.is_zero()
    {
        return Err(RealAlgebraicError::InvalidIsolatingInterval);
    }
    let lower_variations = sign_variations_at(sturm, lower, context)?;
    let upper_variations = sign_variations_at(sturm, upper, context)?;
    lower_variations
        .checked_sub(upper_variations)
        .ok_or(RealAlgebraicError::InvariantViolation(
            "Sturm variations increased across an interval",
        ))
}

pub(super) fn split_nonroot_point(
    polynomial: &UniPoly,
    interval: &RationalInterval,
    context: &mut AlgebraicContext,
) -> Result<BigRational, RealAlgebraicError> {
    let width = &interval.upper - &interval.lower;
    let center = (&interval.lower + &interval.upper) / BigInt::from(2u8);
    let mut denominator = BigInt::from(4u8);
    for _ in 0..context.limits.max_refinements {
        let offset = &width / &BigRational::from_integer(denominator.clone());
        for candidate in [&center - &offset, &center + &offset] {
            context.bump_refinement()?;
            context.check_rational(&candidate)?;
            if polynomial.evaluate(&candidate, context)?.is_zero() {
                continue;
            }
            if interval.lower < candidate && candidate < interval.upper {
                return Ok(candidate);
            }
        }
        denominator <<= 1usize;
    }
    Err(context.resource_error(RealAlgebraicResource::Refinements))
}

pub(super) fn refine_interval(
    polynomial: &UniPoly,
    sturm: &[UniPoly],
    interval: &RationalInterval,
    context: &mut AlgebraicContext,
) -> Result<RationalInterval, RealAlgebraicError> {
    let split = split_nonroot_point(polynomial, interval, context)?;
    let left_count = roots_in_interval(polynomial, sturm, &interval.lower, &split, context)?;
    if left_count == 1 {
        RationalInterval::new(interval.lower.clone(), split)
    } else if left_count == 0 {
        RationalInterval::new(split, interval.upper.clone())
    } else {
        Err(RealAlgebraicError::InvariantViolation(
            "refinement split a one-root interval into multiple left roots",
        ))
    }
}

pub(super) fn cauchy_bound(
    polynomial: &UniPoly,
    context: &mut AlgebraicContext,
) -> Result<BigRational, RealAlgebraicError> {
    let leading = polynomial
        .coefficients
        .last()
        .ok_or(RealAlgebraicError::ZeroPolynomial)?
        .abs();
    let mut maximum = BigRational::zero();
    for coefficient in polynomial
        .coefficients
        .iter()
        .take(polynomial.coefficients.len() - 1)
    {
        context.bump_polynomial_step()?;
        let ratio = coefficient.abs() / &leading;
        context.check_rational(&ratio)?;
        maximum = maximum.max(ratio);
    }
    let numerator = maximum.numer();
    let denominator = maximum.denom();
    let floor = numerator / denominator;
    let remainder = numerator % denominator;
    let ceil = if remainder.is_zero() {
        floor
    } else {
        floor + 1
    };
    let bound = BigRational::from_integer(ceil + 2);
    context.check_rational(&bound)?;
    Ok(bound)
}
