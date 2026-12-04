use super::{IntegrationError, IntegrationResource, RationalIntegrationLimits};
use crate::polynomial::Monomial;
use crate::{Polynomial, RationalFunction, Symbol};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct UniPoly {
    pub(super) coefficients: Vec<BigRational>,
}

impl UniPoly {
    pub(super) fn new(mut coefficients: Vec<BigRational>) -> Self {
        if coefficients.is_empty() {
            coefficients.push(BigRational::zero());
        }
        while coefficients.len() > 1 && coefficients.last().is_some_and(|value| value.is_zero()) {
            coefficients.pop();
        }
        Self { coefficients }
    }

    pub(super) fn zero() -> Self {
        Self::new(vec![BigRational::zero()])
    }

    pub(super) fn one() -> Self {
        Self::new(vec![BigRational::one()])
    }

    pub(super) fn is_zero(&self) -> bool {
        self.coefficients
            .iter()
            .all(|coefficient| coefficient.is_zero())
    }

    pub(super) fn degree(&self) -> Option<usize> {
        (!self.is_zero()).then_some(self.coefficients.len() - 1)
    }

    pub(super) fn coefficient(&self, degree: usize) -> BigRational {
        self.coefficients
            .get(degree)
            .cloned()
            .unwrap_or_else(BigRational::zero)
    }

    pub(super) fn leading_coefficient(&self) -> Option<&BigRational> {
        self.degree().map(|degree| &self.coefficients[degree])
    }

    pub(super) fn sub(&self, other: &Self) -> Self {
        let length = self.coefficients.len().max(other.coefficients.len());
        Self::new(
            (0..length)
                .map(|degree| self.coefficient(degree) - other.coefficient(degree))
                .collect(),
        )
    }

    pub(super) fn add(&self, other: &Self) -> Self {
        let length = self.coefficients.len().max(other.coefficients.len());
        Self::new(
            (0..length)
                .map(|degree| self.coefficient(degree) + other.coefficient(degree))
                .collect(),
        )
    }

    pub(super) fn scale(&self, scalar: &BigRational) -> Self {
        Self::new(
            self.coefficients
                .iter()
                .map(|coefficient| coefficient * scalar)
                .collect(),
        )
    }

    pub(super) fn mul(&self, other: &Self) -> Result<Self, IntegrationError> {
        if self.is_zero() || other.is_zero() {
            return Ok(Self::zero());
        }
        let length = self
            .coefficients
            .len()
            .checked_add(other.coefficients.len())
            .and_then(|value| value.checked_sub(1))
            .ok_or_else(|| resource_limit(IntegrationResource::Degree, u64::MAX))?;
        let mut product = vec![BigRational::zero(); length];
        for (left_degree, left_coefficient) in self.coefficients.iter().enumerate() {
            for (right_degree, right_coefficient) in other.coefficients.iter().enumerate() {
                product[left_degree + right_degree] += left_coefficient * right_coefficient;
            }
        }
        Ok(Self::new(product))
    }

    pub(super) fn derivative(&self) -> Self {
        if self.coefficients.len() <= 1 {
            return Self::zero();
        }
        Self::new(
            self.coefficients
                .iter()
                .enumerate()
                .skip(1)
                .map(|(degree, coefficient)| coefficient * BigInt::from(degree))
                .collect(),
        )
    }

    pub(super) fn evaluate(&self, value: &BigRational) -> BigRational {
        self.coefficients
            .iter()
            .rev()
            .fold(BigRational::zero(), |accumulator, coefficient| {
                accumulator * value + coefficient
            })
    }

    pub(super) fn div_rem(&self, divisor: &Self) -> Result<(Self, Self), IntegrationError> {
        if divisor.is_zero() {
            return Err(IntegrationError::PolynomialDivisionByZero);
        }
        let Some(dividend_degree) = self.degree() else {
            return Ok((Self::zero(), Self::zero()));
        };
        let divisor_degree = divisor.degree().expect("divisor is nonzero");
        if dividend_degree < divisor_degree {
            return Ok((Self::zero(), self.clone()));
        }
        let mut quotient = vec![BigRational::zero(); dividend_degree - divisor_degree + 1];
        let mut remainder = self.clone();
        while let Some(remainder_degree) = remainder.degree() {
            if remainder_degree < divisor_degree {
                break;
            }
            let shift = remainder_degree - divisor_degree;
            let factor =
                &remainder.coefficients[remainder_degree] / &divisor.coefficients[divisor_degree];
            quotient[shift] += factor.clone();
            let mut product = vec![BigRational::zero(); shift + divisor.coefficients.len()];
            for (degree, coefficient) in divisor.coefficients.iter().enumerate() {
                product[shift + degree] = coefficient * &factor;
            }
            remainder = remainder.sub(&Self::new(product));
        }
        Ok((Self::new(quotient), remainder))
    }

    pub(super) fn exact_div(&self, divisor: &Self) -> Result<Self, IntegrationError> {
        let (quotient, remainder) = self.div_rem(divisor)?;
        if remainder.is_zero() {
            Ok(quotient)
        } else {
            Err(IntegrationError::PolynomialDivisionFailure)
        }
    }

    pub(super) fn pow(&self, exponent: usize) -> Result<Self, IntegrationError> {
        let mut result = Self::one();
        for _ in 0..exponent {
            result = result.mul(self)?;
        }
        Ok(result)
    }

    pub(super) fn divide_linear(&self, root: &BigRational) -> Option<Self> {
        let degree = self.degree()?;
        if degree == 0 {
            return None;
        }
        let mut quotient = vec![BigRational::zero(); degree];
        quotient[degree - 1] = self.coefficients[degree].clone();
        for index in (1..degree).rev() {
            quotient[index - 1] = &self.coefficients[index] + root * &quotient[index];
        }
        let remainder = &self.coefficients[0] + root * &quotient[0];
        remainder.is_zero().then(|| Self::new(quotient))
    }
}

pub(super) fn dense_from_polynomial(
    polynomial: &Polynomial,
    variable: &Symbol,
    limits: RationalIntegrationLimits,
) -> Result<UniPoly, IntegrationError> {
    let mut coefficients = vec![BigRational::zero()];
    for (exponents, coefficient) in polynomial.terms() {
        if exponents.len() != polynomial.variables().len() {
            return Err(IntegrationError::NotUnivariate);
        }
        let mut degree = 0usize;
        for (symbol, exponent) in polynomial.variables().iter().zip(exponents) {
            if *exponent > 0 {
                if symbol != variable {
                    return Err(IntegrationError::VariableMismatch {
                        requested: variable.name().to_owned(),
                        found: symbol.name().to_owned(),
                    });
                }
                degree = usize::try_from(*exponent).map_err(|_| {
                    resource_limit(IntegrationResource::Degree, limits.max_degree as u64)
                })?;
            }
        }
        check_degree(degree, limits)?;
        if coefficients.len() <= degree {
            coefficients.resize(degree + 1, BigRational::zero());
        }
        coefficients[degree] += coefficient;
    }
    let dense = UniPoly::new(coefficients);
    check_dense_coefficients(&dense, limits)?;
    Ok(dense)
}

pub(super) fn polynomial_from_dense(polynomial: &UniPoly, variable: &Symbol) -> Polynomial {
    let Some(degree) = polynomial.degree() else {
        return Polynomial::zero();
    };
    let variables = if degree > 0 {
        vec![variable.clone()]
    } else {
        Vec::new()
    };
    let mut terms = BTreeMap::new();
    for (exponent, coefficient) in polynomial.coefficients.iter().enumerate() {
        if coefficient.is_zero() {
            continue;
        }
        let powers = if degree > 0 {
            vec![u32::try_from(exponent).expect("integration degree is within u32")]
        } else {
            Vec::new()
        };
        terms.insert(Monomial(powers.into_boxed_slice()), coefficient.clone());
    }
    Polynomial { variables, terms }
}

pub(super) fn rational_function_from_dense(
    numerator: &UniPoly,
    denominator: &UniPoly,
    variable: &Symbol,
) -> Result<RationalFunction, IntegrationError> {
    Ok(RationalFunction::new(
        polynomial_from_dense(numerator, variable),
        polynomial_from_dense(denominator, variable),
    )?)
}

pub(super) fn check_degree(
    degree: usize,
    limits: RationalIntegrationLimits,
) -> Result<(), IntegrationError> {
    if degree > limits.max_degree {
        Err(resource_limit(
            IntegrationResource::Degree,
            limits.max_degree as u64,
        ))
    } else {
        Ok(())
    }
}

pub(super) fn check_coefficient(
    coefficient: &BigRational,
    limits: RationalIntegrationLimits,
) -> Result<(), IntegrationError> {
    let bits = coefficient.numer().bits().max(coefficient.denom().bits());
    if bits > limits.max_coefficient_bits {
        Err(resource_limit(
            IntegrationResource::CoefficientBits,
            limits.max_coefficient_bits,
        ))
    } else {
        Ok(())
    }
}

pub(super) fn check_dense_coefficients(
    polynomial: &UniPoly,
    limits: RationalIntegrationLimits,
) -> Result<(), IntegrationError> {
    for coefficient in &polynomial.coefficients {
        check_coefficient(coefficient, limits)?;
    }
    Ok(())
}

pub(super) fn resource_limit(resource: IntegrationResource, limit: u64) -> IntegrationError {
    IntegrationError::ResourceLimit { resource, limit }
}
