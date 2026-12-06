//! Exact polynomial preparation and structural preflight for the root finder.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::math::{
    BinaryPrecision, EliminationError, EliminationLimits, FactorizationLimits,
    FactorizationOutcome, MAX_NUMERIC_RATIONAL_BITS, discriminant_with_limits,
    factor_univariate_polynomial_with_limits,
};
use crate::{Polynomial, Symbol};

use super::{
    MAX_NUMERICAL_ROOT_DEGREE, MAX_NUMERICAL_ROOT_TERMS, NumericalRootError, NumericalRootResource,
    RootPrecisionEvidence,
};

#[derive(Clone, Debug)]
pub(super) struct PolynomialData {
    pub(super) polynomial: Polynomial,
    pub(super) coefficients: Vec<BigRational>,
}

pub(super) fn polynomial_data(
    polynomial: Polynomial,
    variable: &Symbol,
    estimated_degree: usize,
) -> Result<PolynomialData, NumericalRootError> {
    if polynomial.term_count() > MAX_NUMERICAL_ROOT_TERMS {
        return Err(NumericalRootError::ResourceLimit {
            resource: NumericalRootResource::PolynomialTerms,
            limit: MAX_NUMERICAL_ROOT_TERMS,
        });
    }
    for symbol in polynomial.variables() {
        if symbol != variable {
            return Err(NumericalRootError::OtherVariable {
                name: symbol.name().to_owned(),
            });
        }
    }
    let variable_index = polynomial
        .variables()
        .iter()
        .position(|symbol| symbol == variable);
    let mut coefficients = vec![BigRational::zero(); estimated_degree.saturating_add(1)];
    for (exponents, coefficient) in polynomial.terms() {
        let degree = variable_index
            .and_then(|index| exponents.get(index).copied())
            .unwrap_or(0) as usize;
        if degree > estimated_degree {
            return Err(NumericalRootError::UnsupportedExpression);
        }
        coefficients[degree] += coefficient;
    }
    trim_coefficients(&mut coefficients);
    for coefficient in &coefficients {
        if coefficient.numer().bits() > MAX_NUMERIC_RATIONAL_BITS
            || coefficient.denom().bits() > MAX_NUMERIC_RATIONAL_BITS
        {
            return Err(NumericalRootError::ResourceLimit {
                resource: NumericalRootResource::CoefficientBits,
                limit: usize::try_from(MAX_NUMERIC_RATIONAL_BITS).unwrap_or(usize::MAX),
            });
        }
    }
    Ok(PolynomialData {
        polynomial,
        coefficients,
    })
}

fn trim_coefficients(coefficients: &mut Vec<BigRational>) {
    while coefficients.last().is_some_and(Zero::is_zero) {
        coefficients.pop();
    }
}

pub(super) fn dense_coefficients(
    polynomial: &Polynomial,
    variable: &Symbol,
) -> Option<Vec<BigRational>> {
    if polynomial
        .variables()
        .iter()
        .any(|symbol| symbol != variable)
    {
        return None;
    }
    let variable_index = polynomial
        .variables()
        .iter()
        .position(|symbol| symbol == variable);
    let degree = polynomial
        .terms()
        .map(|(exponents, _)| {
            variable_index
                .and_then(|index| exponents.get(index).copied())
                .unwrap_or(0) as usize
        })
        .max()
        .unwrap_or(0);
    let mut coefficients = vec![BigRational::zero(); degree.saturating_add(1)];
    for (exponents, coefficient) in polynomial.terms() {
        let exponent = variable_index
            .and_then(|index| exponents.get(index).copied())
            .unwrap_or(0) as usize;
        coefficients[exponent] += coefficient;
    }
    trim_coefficients(&mut coefficients);
    Some(coefficients)
}

pub(super) fn check_multiplicity(polynomial: &Polynomial) -> Result<(), NumericalRootError> {
    let limits = FactorizationLimits {
        max_degree: MAX_NUMERICAL_ROOT_DEGREE,
        ..FactorizationLimits::default()
    };
    let factorization = factor_univariate_polynomial_with_limits(polynomial, limits)?;
    match factorization {
        FactorizationOutcome::Complete(factorization) => {
            if let Some(factor) = factorization
                .factors()
                .iter()
                .find(|factor| factor.multiplicity() > 1)
            {
                return Err(NumericalRootError::MultipleRootDetected {
                    multiplicity: factor.multiplicity(),
                });
            }
        }
        FactorizationOutcome::Zero => return Err(NumericalRootError::InfiniteRootSet),
        FactorizationOutcome::Unsupported(_) => {
            return Err(NumericalRootError::UnsupportedExpression);
        }
        FactorizationOutcome::ResourceExhausted(limit) => {
            return Err(NumericalRootError::ResourceLimit {
                resource: NumericalRootResource::Factorization,
                limit: usize::try_from(limit.limit).unwrap_or(usize::MAX),
            });
        }
    }
    Ok(())
}

pub(super) fn check_root_separation(
    data: &PolynomialData,
    variable: &Symbol,
    precision: BinaryPrecision,
) -> Result<(), NumericalRootError> {
    let degree = data.coefficients.len() - 1;
    if degree < 2 {
        return Ok(());
    }
    let limits = EliminationLimits {
        max_sylvester_dimension: 2 * MAX_NUMERICAL_ROOT_DEGREE,
        max_input_terms: MAX_NUMERICAL_ROOT_TERMS,
        max_intermediate_terms: 8_192,
    };
    let discriminant = discriminant_with_limits(&data.polynomial, variable, &limits)?;
    let discriminant_value = constant_polynomial_value(&discriminant).ok_or(
        EliminationError::Invariant("univariate discriminant was not constant"),
    )?;
    if discriminant_value.is_zero() {
        return Err(NumericalRootError::MultipleRootDetected { multiplicity: 2 });
    }

    let leading = rational_abs(&data.coefficients[degree]);
    let mut maximum_ratio = BigRational::zero();
    for coefficient in &data.coefficients[..degree] {
        let ratio = rational_abs(coefficient) / &leading;
        if ratio > maximum_ratio {
            maximum_ratio = ratio;
        }
    }
    let root_bound = BigRational::one() + maximum_ratio;
    let pair_count = degree.saturating_mul(degree.saturating_sub(1)) / 2;
    let discriminant_product =
        rational_abs(&discriminant_value) / rational_pow(&leading, 2 * degree - 2);
    let maximum_other_pair_distance = BigRational::from_integer(BigInt::from(2)) * root_bound;
    let lower_bound_squared =
        discriminant_product / rational_pow(&maximum_other_pair_distance, 2 * (pair_count - 1));
    let resolution = power_of_two_reciprocal(precision.bits());
    let resolution_squared = &resolution * &resolution;
    if lower_bound_squared <= resolution_squared {
        return Err(
            NumericalRootError::InsufficientPrecisionToDistinguishRoots {
                requested_bits: precision.bits(),
                evidence: RootPrecisionEvidence::GlobalSeparationLowerBound {
                    lower_bound_squared,
                },
            },
        );
    }
    Ok(())
}

fn constant_polynomial_value(polynomial: &Polynomial) -> Option<BigRational> {
    let mut result = BigRational::zero();
    for (exponents, coefficient) in polynomial.terms() {
        if exponents.iter().any(|exponent| *exponent != 0) {
            return None;
        }
        result += coefficient;
    }
    Some(result)
}

fn rational_abs(value: &BigRational) -> BigRational {
    if value.is_negative() {
        -value.clone()
    } else {
        value.clone()
    }
}

fn rational_pow(value: &BigRational, mut exponent: usize) -> BigRational {
    let mut base = value.clone();
    let mut result = BigRational::one();
    while exponent != 0 {
        if exponent & 1 == 1 {
            result *= &base;
        }
        exponent >>= 1;
        if exponent != 0 {
            base = &base * &base;
        }
    }
    result
}

pub(super) fn power_of_two_reciprocal(bits: u32) -> BigRational {
    BigRational::new(BigInt::one(), BigInt::one() << bits)
}

pub(super) fn derivative_coefficients(coefficients: &[BigRational]) -> Vec<BigRational> {
    let mut derivative = coefficients
        .iter()
        .enumerate()
        .skip(1)
        .map(|(degree, coefficient)| coefficient * BigRational::from_integer(BigInt::from(degree)))
        .collect::<Vec<_>>();
    trim_coefficients(&mut derivative);
    derivative
}
