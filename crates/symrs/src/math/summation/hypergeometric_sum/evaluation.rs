use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::rational::univariate_prs::has_integer_root_in_interval;

use crate::math::rational_function::{RationalFunction, RationalFunctionError};
use crate::math::univariate::{PolynomialConversionError, UniPolynomial, VariableMismatch};

use crate::Symbol;

use super::{FiniteSumError, FiniteSumLimits, FiniteSumResource};

pub(super) fn validate_rational_part(
    rational_part: &RationalFunction,
    variable: &Symbol,
) -> Result<(), FiniteSumError> {
    for polynomial in [rational_part.numerator(), rational_part.denominator()] {
        UniPolynomial::sparse_degree(polynomial, variable)
            .map_err(|VariableMismatch(name)| FiniteSumError::OtherVariable(name))?;
    }
    Ok(())
}

pub(super) fn summation_interval(lower: &BigInt, upper: &BigInt) -> Option<(BigInt, BigInt, i8)> {
    if lower <= upper {
        Some((lower.clone(), upper.clone(), 1))
    } else {
        let first = upper + BigInt::one();
        let last = lower - BigInt::one();
        (first <= last).then_some((first, last, -1))
    }
}

pub(super) fn function_is_regular(
    function: &RationalFunction,
    variable: &Symbol,
    lower: &BigInt,
    upper: &BigInt,
    limits: &FiniteSumLimits,
) -> Result<bool, FiniteSumError> {
    let denominator = match UniPolynomial::from_polynomial(
        function.denominator(),
        variable,
        limits.gosper.max_degree,
    ) {
        Ok(denominator) => denominator,
        Err(PolynomialConversionError::VariableMismatch(VariableMismatch(name))) => {
            return Err(FiniteSumError::OtherVariable(name));
        }
        Err(PolynomialConversionError::DegreeLimit { .. }) => return Ok(false),
    };
    match has_integer_root_in_interval(&denominator, lower, upper, limits.max_domain_scan) {
        Ok(Some(index)) => Err(FiniteSumError::PoleAt { index }),
        Ok(None) => Ok(true),
        Err(_) => Ok(false),
    }
}

pub(super) fn evaluate(
    function: &RationalFunction,
    variable: &Symbol,
    index: &BigInt,
) -> Result<BigRational, FiniteSumError> {
    function
        .evaluate(&HashMap::from([(
            variable.clone(),
            BigRational::from_integer(index.clone()),
        )]))
        .map_err(|error| match error {
            RationalFunctionError::UndefinedAtPoint => FiniteSumError::PoleAt {
                index: index.clone(),
            },
            other => FiniteSumError::RationalFunction(other),
        })
}

pub(super) fn rational_power(
    base: &BigRational,
    exponent: &BigInt,
    limits: &FiniteSumLimits,
) -> Result<BigRational, FiniteSumError> {
    if base.is_one() {
        return Ok(BigRational::one());
    }
    if base == &-BigRational::one() {
        return Ok(if exponent % BigInt::from(2) == BigInt::zero() {
            BigRational::one()
        } else {
            -BigRational::one()
        });
    }
    let magnitude = exponent.abs();
    let base_bits = base.numer().bits().max(base.denom().bits());
    let estimated_bits = &magnitude * BigInt::from(base_bits.max(1));
    if estimated_bits > BigInt::from(limits.max_power_bits) {
        return Err(FiniteSumResource::PowerBits {
            bits: estimated_bits,
            maximum: limits.max_power_bits,
        }
        .into());
    }
    let mut remaining = magnitude;
    let mut factor = base.clone();
    let mut result = BigRational::one();
    while !remaining.is_zero() {
        if (&remaining & BigInt::one()) == BigInt::one() {
            result *= &factor;
            check_rational_bits(&result, limits)?;
        }
        remaining >>= 1;
        if !remaining.is_zero() {
            factor = &factor * &factor;
            check_rational_bits(&factor, limits)?;
        }
    }
    if exponent.is_negative() {
        result = BigRational::one() / result;
        check_rational_bits(&result, limits)?;
    }
    Ok(result)
}

pub(super) fn check_evaluation_size(
    function: &RationalFunction,
    index: &BigInt,
    limits: &FiniteSumLimits,
) -> Result<(), FiniteSumError> {
    let bound_bits = index.bits();
    for polynomial in [function.numerator(), function.denominator()] {
        let degree = polynomial
            .terms()
            .map(|(exponents, _)| exponents.iter().map(|exponent| u64::from(*exponent)).sum())
            .max()
            .unwrap_or(0);
        let coefficient_bits = polynomial
            .terms()
            .map(|(_, coefficient)| coefficient.numer().bits().max(coefficient.denom().bits()))
            .max()
            .unwrap_or(0);
        let term_bits = degree
            .saturating_mul(bound_bits)
            .saturating_add(coefficient_bits)
            .saturating_add(usize::BITS as u64);
        if term_bits > limits.max_coefficient_bits {
            return Err(FiniteSumResource::CoefficientBits {
                bits: term_bits,
                maximum: limits.max_coefficient_bits,
            }
            .into());
        }
    }
    Ok(())
}

pub(super) fn check_rational_bits(
    value: &BigRational,
    limits: &FiniteSumLimits,
) -> Result<(), FiniteSumError> {
    let bits = value.numer().bits().max(value.denom().bits());
    if bits > limits.max_coefficient_bits {
        return Err(FiniteSumResource::CoefficientBits {
            bits,
            maximum: limits.max_coefficient_bits,
        }
        .into());
    }
    Ok(())
}
