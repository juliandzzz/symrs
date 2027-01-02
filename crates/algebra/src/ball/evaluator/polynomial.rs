//! Direct sparse polynomial enclosures on a shared outward-rounded binary grid.

use std::collections::{BTreeMap, btree_map::Entry};

use num_bigint::BigInt;
use num_traits::{Signed, Zero};

use super::{BallEvalLimits, Error, RealBall, Result};
use crate::ball::dyadic::{Dyadic, GUARD_BITS, Scale};
use crate::ball::min_precision;
use crate::high_precision::BinaryPrecision;
use crate::{Polynomial, Symbol};

/// Enclose a polynomial on a box without building an expression DAG. Each
/// distinct variable power is computed once per probe. Visits count terms
/// and their nonconstant factors; there is no recursive expression depth.
pub fn evaluate_polynomial(
    polynomial: &Polynomial,
    precision: BinaryPrecision,
    bindings: &BTreeMap<Symbol, RealBall>,
    limits: BallEvalLimits,
) -> Result<RealBall> {
    symrs_core::check_cancelled()?;
    let mut remaining = limits
        .max_visits
        .checked_sub(polynomial.term_count())
        .ok_or(Error::Limit("polynomial visits"))?;
    let variables = polynomial.variables();
    let mut powers = vec![BTreeMap::new(); variables.len()];
    let scale = Scale::new(precision.bits() + GUARD_BITS);
    let mut output_precision = precision;
    let mut sum = Dyadic::point(BigInt::zero());
    for (exponents, coefficient) in polynomial {
        symrs_core::check_cancelled()?;
        if exponents.len() != variables.len() {
            return Err(Error::DimensionMismatch);
        }
        limits.check_rational(coefficient)?;
        let mut term = scale.enclose_rational(coefficient);
        for ((variable, cache), &exponent) in variables.iter().zip(&mut powers).zip(exponents) {
            if exponent == 0 {
                continue;
            }
            symrs_core::check_cancelled()?;
            remaining = remaining
                .checked_sub(1)
                .ok_or(Error::Limit("polynomial visits"))?;
            let factor = match cache.entry(exponent) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let ball = bindings
                        .get(variable)
                        .ok_or_else(|| Error::UnboundSymbol(variable.clone()))?;
                    output_precision = min_precision(output_precision, ball.precision());
                    entry.insert(power(&scale, ball, exponent, limits)?)
                }
            };
            term = scale.mul(&term, factor);
            check_size(&term, &scale, limits)?;
        }
        sum = sum.add(term);
        check_size(&sum, &scale, limits)?;
    }
    let value = RealBall::from_dyadic(&scale, sum, output_precision)?;
    limits.check_size(&value)?;
    Ok(value)
}

fn power(
    scale: &Scale,
    value: &RealBall,
    mut exponent: u32,
    limits: BallEvalLimits,
) -> Result<Dyadic> {
    if exponent > limits.max_exponent {
        return Err(Error::Limit("power exponent"));
    }
    limits.check_size(value)?;
    let mut base = value.to_dyadic(scale);
    let mut result = scale.one();
    while exponent != 0 {
        symrs_core::check_cancelled()?;
        if exponent & 1 == 1 {
            result = scale.mul(&result, &base);
            check_size(&result, scale, limits)?;
        }
        exponent >>= 1;
        if exponent != 0 {
            // Squaring a box crossing zero has lower endpoint zero.
            let crosses_zero = base.lo.is_negative() && base.hi.is_positive();
            base = scale.mul(&base, &base);
            if crosses_zero {
                base.lo = BigInt::zero();
            }
            check_size(&base, scale, limits)?;
        }
    }
    Ok(result)
}

fn check_size(value: &Dyadic, scale: &Scale, limits: BallEvalLimits) -> Result<()> {
    let bits = value.lo.bits().max(value.hi.bits());
    if bits.saturating_sub(u64::from(scale.bits)) > limits.max_value_bits {
        return Err(Error::Limit("polynomial value bits"));
    }
    Ok(())
}
