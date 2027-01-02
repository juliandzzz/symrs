//! Hermite descent on the square-free primary blocks supplied by algebra.

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::PartialFractionTerm;

use crate::{RationalFunction, Symbol, UniPolynomial};

use super::{IntegrationError, RationalIntegrationLimits, dense_from_polynomial};

pub(super) struct SimpleFraction {
    pub numerator: UniPolynomial,
    pub denominator: UniPolynomial,
}

pub(super) fn reduce(
    terms: &[PartialFractionTerm],
    variable: &Symbol,
    limits: RationalIntegrationLimits,
) -> Result<(RationalFunction, Vec<SimpleFraction>), IntegrationError> {
    let mut rational = RationalFunction::zero();
    let mut simple = Vec::new();
    for block in terms.chunk_by(|a, b| a.denominator == b.denominator) {
        let denominator = dense_from_polynomial(&block[0].denominator, variable, limits)?;
        let (part, numerator) = lower_poles(block, &denominator, variable, limits)?;
        rational = rational.add(&part)?;
        if !numerator.is_zero() {
            simple.push(SimpleFraction {
                numerator,
                denominator,
            });
        }
    }
    Ok((rational, simple))
}

fn lower_poles(
    block: &[PartialFractionTerm],
    factor: &UniPolynomial,
    variable: &Symbol,
    limits: RationalIntegrationLimits,
) -> Result<(RationalFunction, UniPolynomial), IntegrationError> {
    let mut digits = block.iter().rev().peekable();
    let order = digits.peek().expect("nonempty primary block").multiplicity;
    if order == 1 {
        let simple = dense_from_polynomial(&block[0].numerator, variable, limits)?;
        return Ok((RationalFunction::zero(), simple));
    }
    let derivative = factor.derivative();
    let inverse = derivative
        .inverse_mod(factor)?
        .ok_or(IntegrationError::PartialFractionFailure)?;
    limits.check_bits(inverse.coefficient_bits())?;
    let mut numerator = UniPolynomial::zero();
    let mut primitive = UniPolynomial::zero();
    let mut power = UniPolynomial::one();
    for k in (1..=order).rev() {
        symrs_core::check_cancelled()?;
        if let Some(term) = digits.next_if(|term| term.multiplicity == k) {
            numerator += dense_from_polynomial(&term.numerator, variable, limits)?;
            limits.check_bits(numerator.coefficient_bits())?;
        }
        if k == 1 {
            break;
        }
        // A/Q^k = (B/Q^(k-1))′ + ((A+(k-1)BQ′)/Q - B′)/Q^(k-1).
        let scale = BigRational::from_integer(BigInt::from(k - 1));
        let correction = numerator
            .try_mul(&inverse)?
            .try_residue(factor)?
            .ok_or(IntegrationError::PolynomialDivisionByZero)?
            .scale(&-scale.recip());
        limits.check_bits(correction.coefficient_bits())?;
        numerator += correction.try_mul(&derivative)?.scale(&scale);
        let (quotient, remainder) = numerator
            .try_div_rem(factor)?
            .ok_or(IntegrationError::PolynomialDivisionByZero)?;
        if !remainder.is_zero() {
            return Err(IntegrationError::PolynomialDivisionFailure);
        }
        numerator = quotient - correction.derivative();
        primitive += correction.try_mul(&power)?;
        power = power.try_mul(factor)?;
        for value in [&numerator, &primitive, &power] {
            limits.check_bits(value.coefficient_bits())?;
        }
    }
    Ok((primitive.to_rational_function(&power, variable)?, numerator))
}
