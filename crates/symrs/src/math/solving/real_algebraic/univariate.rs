//! Dense univariate polynomials over Q with bounded exact work accounting.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::polynomial::Monomial;
use crate::{Polynomial, Symbol};

use super::{RationalInterval, RealAlgebraicError, RealAlgebraicLimits, RealAlgebraicResource};

#[derive(Clone, Debug)]
pub(super) struct UniPoly {
    pub(super) coefficients: Vec<BigRational>,
}

impl UniPoly {
    pub(super) fn new(mut coefficients: Vec<BigRational>) -> Self {
        while coefficients.last().is_some_and(|value| value.is_zero()) {
            coefficients.pop();
        }
        Self { coefficients }
    }

    pub(super) fn zero() -> Self {
        Self {
            coefficients: Vec::new(),
        }
    }

    pub(super) fn degree(&self) -> Option<usize> {
        self.coefficients.len().checked_sub(1)
    }

    pub(super) fn is_zero(&self) -> bool {
        self.coefficients.is_empty()
    }

    pub(super) fn from_polynomial(
        polynomial: &Polynomial,
        context: &mut AlgebraicContext,
    ) -> Result<Self, RealAlgebraicError> {
        if polynomial.variables().len() > 1 {
            return Err(RealAlgebraicError::NotUnivariate);
        }
        if polynomial.is_zero() {
            return Ok(Self::zero());
        }
        let degree = polynomial
            .terms()
            .map(|(exponents, _)| exponents.first().copied().unwrap_or(0) as usize)
            .max()
            .unwrap_or(0);
        context.check_degree(degree)?;
        let mut coefficients = vec![BigRational::zero(); degree + 1];
        for (exponents, coefficient) in polynomial.terms() {
            let exponent = exponents.first().copied().unwrap_or(0) as usize;
            if exponents.len() != polynomial.variables().len() {
                return Err(RealAlgebraicError::InvariantViolation(
                    "polynomial monomial has an inconsistent variable count",
                ));
            }
            context.check_rational(coefficient)?;
            coefficients[exponent] = coefficient.clone();
        }
        let result = Self::new(coefficients);
        context.check_polynomial(&result)?;
        Ok(result)
    }

    pub(super) fn to_polynomial(&self, variable: Symbol) -> Polynomial {
        let mut terms = BTreeMap::new();
        for (degree, coefficient) in self.coefficients.iter().enumerate() {
            if !coefficient.is_zero() {
                let exponent =
                    u32::try_from(degree).expect("degree limit fits polynomial exponents");
                terms.insert(
                    Monomial(vec![exponent].into_boxed_slice()),
                    coefficient.clone(),
                );
            }
        }
        Polynomial {
            variables: vec![variable],
            terms,
        }
    }

    pub(super) fn evaluate(
        &self,
        value: &BigRational,
        context: &mut AlgebraicContext,
    ) -> Result<BigRational, RealAlgebraicError> {
        let mut result = BigRational::zero();
        for coefficient in self.coefficients.iter().rev() {
            context.bump_polynomial_step()?;
            result *= value;
            result += coefficient;
            context.check_rational(&result)?;
        }
        Ok(result)
    }

    pub(super) fn derivative(
        &self,
        context: &mut AlgebraicContext,
    ) -> Result<Self, RealAlgebraicError> {
        let mut result = Vec::with_capacity(self.coefficients.len().saturating_sub(1));
        for (degree, coefficient) in self.coefficients.iter().enumerate().skip(1) {
            context.bump_polynomial_step()?;
            let value = coefficient * BigRational::from_integer(BigInt::from(degree));
            context.check_rational(&value)?;
            result.push(value);
        }
        let result = Self::new(result);
        context.check_polynomial(&result)?;
        Ok(result)
    }

    pub(super) fn negate(
        &self,
        context: &mut AlgebraicContext,
    ) -> Result<Self, RealAlgebraicError> {
        let mut result = Vec::with_capacity(self.coefficients.len());
        for coefficient in &self.coefficients {
            context.bump_polynomial_step()?;
            result.push(-coefficient);
        }
        let result = Self::new(result);
        context.check_polynomial(&result)?;
        Ok(result)
    }

    pub(super) fn scale(
        &self,
        scalar: &BigRational,
        context: &mut AlgebraicContext,
    ) -> Result<Self, RealAlgebraicError> {
        if scalar.is_zero() || self.is_zero() {
            return Ok(Self::zero());
        }
        let mut result = Vec::with_capacity(self.coefficients.len());
        for coefficient in &self.coefficients {
            context.bump_polynomial_step()?;
            let value = coefficient * scalar;
            context.check_rational(&value)?;
            result.push(value);
        }
        let result = Self::new(result);
        context.check_polynomial(&result)?;
        Ok(result)
    }

    pub(super) fn divide_remainder(
        &self,
        divisor: &Self,
        context: &mut AlgebraicContext,
    ) -> Result<(Self, Self), RealAlgebraicError> {
        let Some(divisor_degree) = divisor.degree() else {
            return Err(RealAlgebraicError::InvariantViolation(
                "polynomial division by zero",
            ));
        };
        let Some(dividend_degree) = self.degree() else {
            return Ok((Self::zero(), Self::zero()));
        };
        if dividend_degree < divisor_degree {
            return Ok((Self::zero(), self.clone()));
        }
        let mut quotient = vec![BigRational::zero(); dividend_degree - divisor_degree + 1];
        let mut remainder = self.coefficients.clone();
        while remainder.len() > divisor_degree {
            let current_degree = remainder.len() - 1;
            if current_degree < divisor_degree {
                break;
            }
            let shift = current_degree - divisor_degree;
            context.bump_polynomial_step()?;
            let factor = &remainder[current_degree] / &divisor.coefficients[divisor_degree];
            context.check_rational(&factor)?;
            quotient[shift] += &factor;
            for (index, coefficient) in divisor.coefficients.iter().enumerate() {
                context.bump_polynomial_step()?;
                remainder[index + shift] -= &factor * coefficient;
                context.check_rational(&remainder[index + shift])?;
            }
            while remainder.last().is_some_and(|value| value.is_zero()) {
                remainder.pop();
            }
        }
        let quotient = Self::new(quotient);
        let remainder = Self::new(remainder);
        context.check_polynomial(&quotient)?;
        context.check_polynomial(&remainder)?;
        Ok((quotient, remainder))
    }

    pub(super) fn monic(&self, context: &mut AlgebraicContext) -> Result<Self, RealAlgebraicError> {
        let Some(leading) = self.coefficients.last() else {
            return Ok(Self::zero());
        };
        self.scale(&(BigRational::one() / leading), context)
    }

    pub(super) fn positive_normalized(
        &self,
        context: &mut AlgebraicContext,
    ) -> Result<Self, RealAlgebraicError> {
        let Some(leading) = self.coefficients.last() else {
            return Ok(Self::zero());
        };
        self.scale(&(BigRational::one() / leading.abs()), context)
    }

    pub(super) fn gcd(
        &self,
        other: &Self,
        context: &mut AlgebraicContext,
    ) -> Result<Self, RealAlgebraicError> {
        let mut left = self.clone();
        let mut right = other.clone();
        while !right.is_zero() {
            let (_, remainder) = left.divide_remainder(&right, context)?;
            left = right;
            right = remainder;
        }
        left.monic(context)
    }

    pub(super) fn exact_divide(
        &self,
        divisor: &Self,
        context: &mut AlgebraicContext,
    ) -> Result<Self, RealAlgebraicError> {
        let (quotient, remainder) = self.divide_remainder(divisor, context)?;
        if !remainder.is_zero() {
            return Err(RealAlgebraicError::InvariantViolation(
                "expected exact polynomial division",
            ));
        }
        Ok(quotient)
    }

    pub(super) fn square_free_part(
        &self,
        context: &mut AlgebraicContext,
    ) -> Result<Self, RealAlgebraicError> {
        let monic = self.monic(context)?;
        if monic.degree().is_none_or(|degree| degree == 0) {
            return Ok(monic);
        }
        let derivative = monic.derivative(context)?;
        let gcd = monic.gcd(&derivative, context)?;
        monic.exact_divide(&gcd, context)?.monic(context)
    }
}

pub(super) struct AlgebraicContext {
    pub(super) limits: RealAlgebraicLimits,
    pub(super) polynomial_steps: usize,
    pub(super) root_intervals: usize,
    pub(super) refinements: usize,
}

impl AlgebraicContext {
    pub(super) fn new(limits: RealAlgebraicLimits) -> Self {
        Self {
            limits,
            polynomial_steps: 0,
            root_intervals: 0,
            refinements: 0,
        }
    }

    pub(super) fn resource_error(&self, resource: RealAlgebraicResource) -> RealAlgebraicError {
        let limit = match resource {
            RealAlgebraicResource::Degree => self.limits.max_degree,
            RealAlgebraicResource::CoefficientBits => {
                return RealAlgebraicError::ResourceLimit {
                    resource,
                    limit: self.limits.max_coefficient_bits,
                };
            }
            RealAlgebraicResource::PolynomialSteps => self.limits.max_polynomial_steps,
            RealAlgebraicResource::RootIntervals => self.limits.max_root_intervals,
            RealAlgebraicResource::Refinements => self.limits.max_refinements,
        };
        RealAlgebraicError::ResourceLimit {
            resource,
            limit: u64::try_from(limit).unwrap_or(u64::MAX),
        }
    }

    pub(super) fn check_degree(&self, degree: usize) -> Result<(), RealAlgebraicError> {
        if degree > self.limits.max_degree {
            return Err(self.resource_error(RealAlgebraicResource::Degree));
        }
        Ok(())
    }

    pub(super) fn check_rational(&self, value: &BigRational) -> Result<(), RealAlgebraicError> {
        let bits = value.numer().bits().max(value.denom().bits());
        if bits > self.limits.max_coefficient_bits {
            return Err(self.resource_error(RealAlgebraicResource::CoefficientBits));
        }
        Ok(())
    }

    pub(super) fn check_polynomial(&self, polynomial: &UniPoly) -> Result<(), RealAlgebraicError> {
        if let Some(degree) = polynomial.degree() {
            self.check_degree(degree)?;
        }
        for coefficient in &polynomial.coefficients {
            self.check_rational(coefficient)?;
        }
        Ok(())
    }

    pub(super) fn check_interval(
        &self,
        interval: &RationalInterval,
    ) -> Result<(), RealAlgebraicError> {
        self.check_rational(&interval.lower)?;
        self.check_rational(&interval.upper)
    }

    pub(super) fn bump_polynomial_step(&mut self) -> Result<(), RealAlgebraicError> {
        self.polynomial_steps = self
            .polynomial_steps
            .checked_add(1)
            .ok_or_else(|| self.resource_error(RealAlgebraicResource::PolynomialSteps))?;
        if self.polynomial_steps > self.limits.max_polynomial_steps {
            return Err(self.resource_error(RealAlgebraicResource::PolynomialSteps));
        }
        Ok(())
    }

    pub(super) fn bump_root_interval(&mut self) -> Result<(), RealAlgebraicError> {
        self.root_intervals = self
            .root_intervals
            .checked_add(1)
            .ok_or_else(|| self.resource_error(RealAlgebraicResource::RootIntervals))?;
        if self.root_intervals > self.limits.max_root_intervals {
            return Err(self.resource_error(RealAlgebraicResource::RootIntervals));
        }
        Ok(())
    }

    pub(super) fn bump_refinement(&mut self) -> Result<(), RealAlgebraicError> {
        self.refinements = self
            .refinements
            .checked_add(1)
            .ok_or_else(|| self.resource_error(RealAlgebraicResource::Refinements))?;
        if self.refinements > self.limits.max_refinements {
            return Err(self.resource_error(RealAlgebraicResource::Refinements));
        }
        Ok(())
    }
}
