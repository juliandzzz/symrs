//! Shared solver context, resource accounting, and work limits.

use std::time::{Duration, Instant};

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_core::WorkGuard;

use super::{
    PolynomialSolveError, PolynomialSolverLimits, PolynomialSolverResource, PolynomialSolverStats,
};

pub(super) struct SolverContext {
    pub(super) limits: PolynomialSolverLimits,
    statistics: PolynomialSolverStats,
    recursive_calls: WorkGuard,
    specialization_branches: WorkGuard,
    factorization_steps: WorkGuard,
    rational_root_candidates: WorkGuard,
}

impl SolverContext {
    pub(super) fn new(limits: PolynomialSolverLimits) -> Self {
        Self {
            limits,
            statistics: PolynomialSolverStats::default(),
            recursive_calls: WorkGuard::with_limit(Some(limits.max_recursive_calls)),
            specialization_branches: WorkGuard::with_limit(Some(
                limits.max_specialization_branches,
            )),
            factorization_steps: WorkGuard::with_limit(Some(limits.max_factorization_steps)),
            rational_root_candidates: WorkGuard::with_limit(Some(
                limits.max_rational_root_candidates,
            )),
        }
    }

    pub(super) fn into_statistics(
        self,
        solutions_verified: usize,
        verification_time: Duration,
    ) -> PolynomialSolverStats {
        PolynomialSolverStats {
            solutions_verified,
            verification_time,
            recursive_calls: self.recursive_calls.used(),
            specialization_branches: self.specialization_branches.used(),
            factorization_steps: self.factorization_steps.used(),
            rational_root_candidates: self.rational_root_candidates.used(),
            ..self.statistics
        }
    }

    pub(super) fn visit_fiber(&mut self) -> Result<(), PolynomialSolveError> {
        self.recursive_calls.tick().map_err(|error| {
            error.into_error(|limit| {
                solver_limit_error(PolynomialSolverResource::RecursiveCalls, limit)
            })
        })
    }

    pub(super) fn begin_specialization(&mut self) -> Result<Instant, PolynomialSolveError> {
        self.specialization_branches.tick().map_err(|error| {
            error.into_error(|limit| {
                solver_limit_error(PolynomialSolverResource::SpecializationBranches, limit)
            })
        })?;
        Ok(Instant::now())
    }

    pub(super) fn finish_specialization(&mut self, started: Instant) {
        let stats = &mut self.statistics;
        stats.recursive_specialization_time = stats
            .recursive_specialization_time
            .saturating_add(started.elapsed());
    }

    pub(super) fn record_roots(&mut self, count: usize, elapsed: Duration) {
        let stats = &mut self.statistics;
        stats.rational_root_extraction_time =
            stats.rational_root_extraction_time.saturating_add(elapsed);
        stats.rational_roots_found = stats.rational_roots_found.saturating_add(count);
    }

    pub(super) fn factorization_step(&mut self) -> Result<(), PolynomialSolveError> {
        self.factorization_steps.tick().map_err(|error| {
            error.into_error(|limit| {
                solver_limit_error(PolynomialSolverResource::FactorizationSteps, limit)
            })
        })
    }

    pub(super) fn charge_candidates(&mut self, count: usize) -> Result<(), PolynomialSolveError> {
        self.rational_root_candidates
            .charge(count)
            .map_err(|error| {
                error.into_error(|limit| {
                    solver_limit_error(PolynomialSolverResource::RationalRootCandidates, limit)
                })
            })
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
        crate::check_cancelled()?;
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

    pub(super) fn record_basis(&mut self, basis: &crate::math::GroebnerStats, elapsed: Duration) {
        let stats = &mut self.statistics;
        stats.groebner_computations = stats.groebner_computations.saturating_add(1);
        stats.groebner_time = stats.groebner_time.saturating_add(elapsed);
        stats.max_intermediate_terms = stats
            .max_intermediate_terms
            .max(basis.max_intermediate_terms);
        stats.peak_basis_terms = stats.peak_basis_terms.max(basis.peak_basis_terms);
        stats.max_coefficient_bits = stats.max_coefficient_bits.max(basis.max_coefficient_bits);
    }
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
