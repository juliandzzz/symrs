//! Shared solver context, resource accounting, and work limits.

use num_bigint::BigInt;
use num_rational::BigRational;

use super::{
    PolynomialSolveError, PolynomialSolverLimits, PolynomialSolverResource, PolynomialSolverStats,
};

pub(super) struct SolverContext {
    pub(super) limits: PolynomialSolverLimits,
    pub(super) statistics: PolynomialSolverStats,
}

impl SolverContext {
    pub(super) fn new(limits: PolynomialSolverLimits) -> Self {
        Self {
            limits,
            statistics: PolynomialSolverStats::default(),
        }
    }

    pub(super) fn check_rational(
        &mut self,
        value: &BigRational,
    ) -> Result<(), PolynomialSolveError> {
        self.check_coefficient_bits(value.numer().bits().max(value.denom().bits()))
    }

    pub(super) fn check_bigint(&mut self, value: &BigInt) -> Result<(), PolynomialSolveError> {
        self.check_coefficient_bits(value.bits())
    }

    pub(super) fn check_coefficient_bits(&mut self, bits: u64) -> Result<(), PolynomialSolveError> {
        self.statistics.max_coefficient_bits = self.statistics.max_coefficient_bits.max(bits);
        if bits > self.limits.groebner.max_coefficient_bits {
            return Err(PolynomialSolveError::ResourceLimit {
                resource: PolynomialSolverResource::CoefficientBits,
                limit: self.limits.groebner.max_coefficient_bits,
            });
        }
        Ok(())
    }

    pub(super) fn check_terms(&mut self, terms: usize) -> Result<(), PolynomialSolveError> {
        self.statistics.max_intermediate_terms = self.statistics.max_intermediate_terms.max(terms);
        if terms > self.limits.groebner.max_terms_per_polynomial {
            return Err(solver_limit_error(
                PolynomialSolverResource::PolynomialTerms,
                self.limits.groebner.max_terms_per_polynomial,
            ));
        }
        Ok(())
    }

    pub(super) fn add_groebner_stats(&mut self, stats: &crate::math::GroebnerStats) {
        self.statistics.max_intermediate_terms = self
            .statistics
            .max_intermediate_terms
            .max(stats.max_intermediate_terms);
        self.statistics.peak_basis_terms =
            self.statistics.peak_basis_terms.max(stats.peak_basis_terms);
        self.statistics.max_coefficient_bits = self
            .statistics
            .max_coefficient_bits
            .max(stats.max_coefficient_bits);
    }
}

pub(super) fn bump(
    counter: &mut usize,
    limit: usize,
    resource: PolynomialSolverResource,
) -> Result<(), PolynomialSolveError> {
    let next = counter
        .checked_add(1)
        .ok_or_else(|| solver_limit_error(resource, limit))?;
    if next > limit {
        return Err(solver_limit_error(resource, limit));
    }
    *counter = next;
    Ok(())
}

pub(super) fn solver_limit_error(
    resource: PolynomialSolverResource,
    limit: usize,
) -> PolynomialSolveError {
    PolynomialSolveError::ResourceLimit {
        resource,
        limit: u64::try_from(limit).unwrap_or(u64::MAX),
    }
}
