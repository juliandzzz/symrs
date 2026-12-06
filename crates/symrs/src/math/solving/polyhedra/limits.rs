//! Resource bounds shared by exact polyhedral algorithms.

use num_rational::BigRational;
use thiserror::Error;

use super::PolyhedronError;
use crate::math::solving::linear_program::LinearProgramLimits;

/// Finite input, intermediate-size, and work bounds for exact polyhedral algorithms.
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
        Self {
            max_dimension: 16,
            max_rows: 256,
            max_operations: 8_000_000,
            max_coefficient_bits: 8_192,
            max_faces: 8_192,
            max_lattice_candidates: 1_000_000,
            max_period: 32,
            linear_program: LinearProgramLimits {
                max_variables: 288,
                max_constraints: 256,
                max_tableau_cells: 150_000,
                ..LinearProgramLimits::default()
            },
        }
    }
}

impl PolyhedronLimits {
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

    /// Sets the exact simplex limits for each redundancy query.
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
    operations: usize,
}

impl Work {
    pub(super) const fn new(limits: PolyhedronLimits) -> Self {
        Self {
            limits,
            operations: 0,
        }
    }

    pub(super) fn charge(&mut self, amount: usize) -> Result<(), PolyhedronError> {
        let resource = PolyhedronResource::Operations;
        self.operations = self
            .operations
            .checked_add(amount)
            .ok_or_else(|| self.error(resource))?;
        self.check_size(resource, self.operations)
    }

    pub(super) fn check_size(
        &self,
        resource: PolyhedronResource,
        amount: usize,
    ) -> Result<(), PolyhedronError> {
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

    pub(super) fn linear_program_limits(&self) -> LinearProgramLimits {
        LinearProgramLimits {
            max_coefficient_bits: self
                .limits
                .linear_program
                .max_coefficient_bits
                .min(self.limits.max_coefficient_bits),
            ..self.limits.linear_program
        }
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
