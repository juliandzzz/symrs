//! Resource bounds shared by exact polyhedral algorithms.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{integer_gcd, integer_lcm};
use symrs_core::WorkGuard;
use thiserror::Error;

use super::PolyhedronError;
use crate::math::solving::linear_program::LinearProgramLimits;

/// Optional input, intermediate-size, and work bounds for exact polyhedral algorithms.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PolyhedronLimits {
    max_dimension: usize,
    max_rows: usize,
    max_operations: usize,
    max_coefficient_bits: u64,
    max_faces: usize,
    max_lattice_candidates: usize,
    max_period: usize,
    pub(super) linear_program: LinearProgramLimits,
}

impl Default for PolyhedronLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl PolyhedronLimits {
    /// Removes configured resource ceilings; cancellation and checked arithmetic still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_dimension: usize::MAX,
            max_rows: usize::MAX,
            max_operations: usize::MAX,
            max_coefficient_bits: u64::MAX,
            max_faces: usize::MAX,
            max_lattice_candidates: usize::MAX,
            max_period: usize::MAX,
            linear_program: LinearProgramLimits::unbounded(),
        }
    }

    /// Sets the maximum ambient dimension (before homogenization).
    #[must_use]
    pub const fn with_max_dimension(mut self, limit: usize) -> Self {
        self.max_dimension = limit;
        self
    }

    /// Sets the maximum size of a stored constraint or generator collection.
    #[must_use]
    pub const fn with_max_rows(mut self, limit: usize) -> Self {
        self.max_rows = limit;
        self
    }

    /// Sets the per-computation budget for polyhedral search and exact arithmetic work.
    #[must_use]
    pub const fn with_max_operations(mut self, limit: usize) -> Self {
        self.max_operations = limit;
        self
    }

    /// Sets the maximum coefficient bit length at checked arithmetic boundaries.
    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, limit: u64) -> Self {
        self.max_coefficient_bits = limit;
        self
    }

    /// Sets the maximum number of faces, including the empty and whole faces.
    #[must_use]
    pub const fn with_max_faces(mut self, limit: usize) -> Self {
        self.max_faces = limit;
        self
    }

    /// Sets the maximum lattice candidates across all interpolation samples.
    #[must_use]
    pub const fn with_max_lattice_candidates(mut self, limit: usize) -> Self {
        self.max_lattice_candidates = limit;
        self
    }

    /// Sets the maximum vertex-denominator period used for Ehrhart interpolation.
    #[must_use]
    pub const fn with_max_period(mut self, limit: usize) -> Self {
        self.max_period = limit;
        self
    }

    /// Sets independent simplex limits for each redundancy query, including intermediate precision.
    #[must_use]
    pub const fn with_linear_program(mut self, limits: LinearProgramLimits) -> Self {
        self.linear_program = limits;
        self
    }
}

/// A budget exhausted by exact polyhedral computation.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum PolyhedronResource {
    #[error("ambient dimension")]
    Dimension,
    #[error("constraint or generator count")]
    Rows,
    #[error("operation count")]
    Operations,
    #[error("coefficient bit length")]
    CoefficientBits,
    #[error("face count")]
    Faces,
    #[error("lattice candidate count")]
    LatticeCandidates,
    #[error("Ehrhart period")]
    Period,
}

pub(super) struct Work {
    pub(super) limits: PolyhedronLimits,
    operations: WorkGuard,
    lattice_candidates: WorkGuard,
}

impl Work {
    pub(super) const fn new(limits: PolyhedronLimits) -> Self {
        Self {
            limits,
            operations: WorkGuard::with_limit(Some(limits.max_operations)),
            lattice_candidates: WorkGuard::with_limit(Some(limits.max_lattice_candidates)),
        }
    }

    pub(super) fn charge(&mut self, amount: usize) -> Result<(), PolyhedronError> {
        self.operations
            .charge(amount)
            .map_err(|error| error.into_error(|_| self.error(PolyhedronResource::Operations)))
    }

    pub(super) fn charge_lattice_candidates(
        &mut self,
        count: usize,
    ) -> Result<(), PolyhedronError> {
        self.lattice_candidates.charge(count).map_err(|error| {
            error.into_error(|_| self.error(PolyhedronResource::LatticeCandidates))
        })?;
        self.charge(count)
    }

    pub(super) fn check_size(
        &self,
        resource: PolyhedronResource,
        amount: usize,
    ) -> Result<(), PolyhedronError> {
        if resource == PolyhedronResource::Dimension
            && std::alloc::Layout::array::<BigRational>(amount).is_err()
        {
            return Err(PolyhedronError::Allocation);
        }
        self.check_amount(resource, amount as u64)
    }

    pub(super) fn check_value(&self, value: &BigRational) -> Result<(), PolyhedronError> {
        self.check_amount(
            PolyhedronResource::CoefficientBits,
            value.numer().bits().max(value.denom().bits()),
        )
    }

    pub(super) fn error(&self, resource: PolyhedronResource) -> PolyhedronError {
        PolyhedronError::ResourceLimit {
            resource,
            limit: self.limit(resource),
        }
    }

    fn check_amount(
        &self,
        resource: PolyhedronResource,
        amount: u64,
    ) -> Result<(), PolyhedronError> {
        crate::check_cancelled()?;
        if amount > self.limit(resource) {
            return Err(self.error(resource));
        }
        Ok(())
    }

    fn limit(&self, resource: PolyhedronResource) -> u64 {
        match resource {
            PolyhedronResource::Dimension => self.limits.max_dimension as u64,
            PolyhedronResource::Rows => self.limits.max_rows as u64,
            PolyhedronResource::Operations => self.limits.max_operations as u64,
            PolyhedronResource::CoefficientBits => self.limits.max_coefficient_bits,
            PolyhedronResource::Faces => self.limits.max_faces as u64,
            PolyhedronResource::LatticeCandidates => self.limits.max_lattice_candidates as u64,
            PolyhedronResource::Period => self.limits.max_period as u64,
        }
    }

    // Positive scaling preserves ray and inequality orientation. Include the affine
    // bound in the content so proportional halfspaces have one primitive key.
    pub(super) fn primitive_row(
        &mut self,
        row: &mut [BigRational],
        mut bound: Option<&mut BigRational>,
    ) -> Result<(), PolyhedronError> {
        self.charge(row.len() + usize::from(bound.is_some()))?;
        let mut gcd = BigInt::zero();
        let mut lcm = BigInt::one();
        for value in row.iter_mut().chain(bound.as_deref_mut()) {
            if !value.is_integer() {
                *value = value.reduced();
                lcm = integer_lcm(&lcm, value.denom());
                // LCM / denominator divides this nonzero primitive coordinate.
                self.check_amount(
                    PolyhedronResource::CoefficientBits,
                    lcm.bits().saturating_sub(value.denom().bits()),
                )?;
            }
            if !gcd.is_one() && !value.is_zero() {
                gcd = integer_gcd(&gcd, value.numer());
            }
        }
        let content = BigRational::new(gcd, lcm);
        for value in row.iter_mut().chain(bound) {
            if !content.is_one() && !value.is_zero() {
                *value /= &content;
            }
            self.check_value(value)?;
        }
        Ok(())
    }

    pub(super) fn dot(
        &mut self,
        left: &[BigRational],
        right: &[BigRational],
    ) -> Result<BigRational, PolyhedronError> {
        self.charge(left.len() + 1)?;
        let mut value = BigRational::default();
        for (lhs, rhs) in left.iter().zip(right) {
            value += lhs * rhs;
            self.check_value(&value)?;
        }
        Ok(value)
    }
}
