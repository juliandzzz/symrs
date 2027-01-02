//! Bounded dense conversion and work accounting for real-algebraic operations.

use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::{
    UniPolynomial,
    rational::univariate_prs::{IntUniPoly, PrsMeter},
};

use crate::Polynomial;

use super::{RationalInterval, RealAlgebraicError, RealAlgebraicLimits, RealAlgebraicResource};

pub(super) struct AlgebraicContext {
    pub(super) limits: RealAlgebraicLimits,
    polynomial_steps: usize,
    root_intervals: usize,
    refinements: usize,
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

    pub(super) fn dense(
        &self,
        polynomial: &Polynomial,
    ) -> Result<UniPolynomial, RealAlgebraicError> {
        crate::check_cancelled()?;
        if polynomial.variables().len() > 1 {
            return Err(RealAlgebraicError::NotUnivariate);
        }
        if polynomial.is_zero() {
            return Ok(UniPolynomial::zero());
        }
        let degree = polynomial
            .terms()
            .map(|(exponents, _)| exponents.first().copied().unwrap_or(0) as usize)
            .max()
            .unwrap_or(0);
        let mut coefficients = self.zero_coefficients(degree)?;
        for (exponents, coefficient) in polynomial.terms() {
            crate::check_cancelled()?;
            let exponent = exponents.first().copied().unwrap_or(0) as usize;
            if exponents.len() != polynomial.variables().len() {
                return Err(RealAlgebraicError::InvariantViolation(
                    "polynomial monomial has an inconsistent variable count",
                ));
            }
            self.check_rational(coefficient)?;
            coefficients[exponent] = coefficient.clone();
        }
        Ok(UniPolynomial::from_coefficients(coefficients))
    }

    pub(super) fn integer(
        &mut self,
        dense: &UniPolynomial,
    ) -> Result<IntUniPoly, RealAlgebraicError> {
        if dense.is_zero() {
            return Err(RealAlgebraicError::ZeroPolynomial);
        }
        let (_, integer) = IntUniPoly::from_uni_polynomial_with_meter(dense, self)?;
        Ok(integer)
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

    pub(super) fn zero_coefficients(
        &self,
        degree: usize,
    ) -> Result<Vec<BigRational>, RealAlgebraicError> {
        self.check_degree(degree)?;
        let overflow = || self.resource_error(RealAlgebraicResource::Degree);
        let length = degree.checked_add(1).ok_or_else(overflow)?;
        let mut coefficients = Vec::new();
        coefficients
            .try_reserve_exact(length)
            .map_err(|_| overflow())?;
        for _ in 0..length {
            crate::check_cancelled()?;
            coefficients.push(BigRational::zero());
        }
        Ok(coefficients)
    }

    pub(super) fn check_degree(&self, degree: usize) -> Result<(), RealAlgebraicError> {
        if degree > self.limits.max_degree {
            return Err(self.resource_error(RealAlgebraicResource::Degree));
        }
        if u32::try_from(degree).is_err() {
            return Err(RealAlgebraicError::ResourceLimit {
                resource: RealAlgebraicResource::Degree,
                limit: u64::from(u32::MAX),
            });
        }
        Ok(())
    }

    pub(super) fn check_rational(&self, value: &BigRational) -> Result<(), RealAlgebraicError> {
        self.check_bits(value.numer().bits().max(value.denom().bits()))
    }

    pub(super) fn check_polynomial(
        &self,
        polynomial: &UniPolynomial,
    ) -> Result<(), RealAlgebraicError> {
        if let Some(degree) = polynomial.degree() {
            self.check_degree(degree)?;
        }
        for coefficient in polynomial.coefficients() {
            crate::check_cancelled()?;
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
        self.step(1)
    }

    pub(super) fn bump_root_interval(&mut self) -> Result<(), RealAlgebraicError> {
        crate::check_cancelled()?;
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
        crate::check_cancelled()?;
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

impl PrsMeter for AlgebraicContext {
    type Error = RealAlgebraicError;

    fn height_bounded(&self) -> bool {
        self.limits.max_coefficient_bits != u64::MAX
    }

    fn step(&mut self, count: usize) -> Result<(), RealAlgebraicError> {
        crate::check_cancelled()?;
        self.polynomial_steps = self
            .polynomial_steps
            .checked_add(count)
            .ok_or_else(|| self.resource_error(RealAlgebraicResource::PolynomialSteps))?;
        if self.polynomial_steps > self.limits.max_polynomial_steps {
            return Err(self.resource_error(RealAlgebraicResource::PolynomialSteps));
        }
        Ok(())
    }

    fn check_bits(&self, bits: u64) -> Result<(), RealAlgebraicError> {
        if bits > self.limits.max_coefficient_bits {
            return Err(self.resource_error(RealAlgebraicResource::CoefficientBits));
        }
        Ok(())
    }
}
