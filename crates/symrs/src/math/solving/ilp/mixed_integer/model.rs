use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

use crate::math::solving::linear_program::{
    LinearProgramError, LinearProgramLimits, LinearProgramResource, StandardFormLinearProgram,
};

/// Resource bounds for exact mixed-integer maximization.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MilpLimits {
    pub(super) max_nodes: usize,
    pub(super) max_cuts: usize,
    pub(super) relaxation: LinearProgramLimits,
}

impl Default for MilpLimits {
    fn default() -> Self {
        Self {
            max_nodes: 1024,
            max_cuts: 4,
            relaxation: LinearProgramLimits::default(),
        }
    }
}

impl MilpLimits {
    /// Sets the total number of processed relaxation nodes, including re-solves after cuts.
    #[must_use]
    pub const fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = max_nodes;
        self
    }

    /// Sets the total number of cuts attempted before using only branching; zero disables cuts.
    #[must_use]
    pub const fn with_max_cuts(mut self, max_cuts: usize) -> Self {
        self.max_cuts = max_cuts;
        self
    }

    /// Sets the size, precision, and pivot limits of each exact simplex solve.
    #[must_use]
    pub const fn with_relaxation_limits(mut self, relaxation: LinearProgramLimits) -> Self {
        self.relaxation = relaxation;
        self
    }
}

/// Construction, exact arithmetic, or search budget error.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum MilpError {
    /// The integrality mask must have one entry per decision variable.
    #[error("the integrality mask has length {actual}; expected {expected}")]
    IntegralityDimension {
        /// Number of decision variables.
        expected: usize,
        /// Actual number of mask entries.
        actual: usize,
    },
    /// The configured search node budget was exhausted before certification.
    #[error("mixed-integer search reached its node limit ({limit})")]
    NodeLimit {
        /// Number of relaxation nodes allowed.
        limit: usize,
    },
    /// The exact relaxation rejected dimensions or exhausted its configured resources.
    #[error(transparent)]
    LinearProgram(#[from] LinearProgramError),
}

/// Maximize `c·x` subject to `A·x = b`, `x >= 0`, and integrality on selected coordinates.
/// Encode inequalities with nonnegative slack variables and free variables as differences.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MixedIntegerLinearProgram(Relaxation);

impl MixedIntegerLinearProgram {
    /// Builds a standard-form rational model; `true` marks integer variables.
    ///
    /// # Errors
    /// Returns an error if the constraint or integrality dimensions do not match.
    pub fn new(
        matrix: Vec<Vec<BigRational>>,
        rhs: Vec<BigRational>,
        objective: Vec<BigRational>,
        integer: Vec<bool>,
    ) -> Result<Self, MilpError> {
        if matrix.len() != rhs.len() {
            return Err(LinearProgramError::ConstraintCountMismatch.into());
        }
        let expected = objective.len();
        for (row, coefficients) in matrix.iter().enumerate() {
            if coefficients.len() != expected {
                let actual = coefficients.len();
                return Err(LinearProgramError::RaggedConstraint {
                    row,
                    expected,
                    actual,
                }
                .into());
            }
        }
        if integer.len() != expected {
            return Err(MilpError::IntegralityDimension {
                expected,
                actual: integer.len(),
            });
        }
        Ok(Self(Relaxation {
            matrix,
            rhs,
            objective,
            integer,
        }))
    }

    pub(super) fn root(&self, limits: LinearProgramLimits) -> Result<&Relaxation, MilpError> {
        check_dimensions(self.0.objective.len(), self.0.rhs.len(), limits)?;
        Ok(&self.0)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Relaxation {
    pub(super) matrix: Vec<Vec<BigRational>>,
    pub(super) rhs: Vec<BigRational>,
    pub(super) objective: Vec<BigRational>,
    pub(super) integer: Vec<bool>,
}

impl Relaxation {
    pub(super) fn lp(&self, feasibility_only: bool) -> StandardFormLinearProgram {
        let objective = if feasibility_only {
            vec![BigRational::zero(); self.objective.len()]
        } else {
            self.objective.clone()
        };
        StandardFormLinearProgram::new(self.matrix.clone(), self.rhs.clone(), objective)
            .expect("all relaxation rows share the objective dimensions")
    }

    pub(super) fn fractional_variable(&self, point: &[BigRational]) -> Option<usize> {
        self.integer
            .iter()
            .zip(point)
            .position(|(integer, value)| *integer && !value.is_integer())
    }

    pub(super) fn split(
        mut self,
        variable: usize,
        floor: &BigInt,
        limits: LinearProgramLimits,
    ) -> Result<[Self; 2], MilpError> {
        let mut lower = self.clone();
        let mut coefficients = vec![BigRational::zero(); self.objective.len()];
        coefficients[variable] = BigRational::one();
        lower.append_inequality(
            coefficients.clone(),
            BigRational::from_integer(floor.clone()),
            true,
            limits,
        )?;
        coefficients[variable] = -BigRational::one();
        self.append_inequality(
            coefficients,
            BigRational::from_integer(-floor - 1),
            true,
            limits,
        )?;
        Ok([lower, self])
    }

    pub(super) fn append_inequality(
        &mut self,
        mut coefficients: Vec<BigRational>,
        rhs: BigRational,
        integer: bool,
        limits: LinearProgramLimits,
    ) -> Result<(), MilpError> {
        check_dimensions(self.objective.len() + 1, self.rhs.len() + 1, limits)?;
        for row in &mut self.matrix {
            row.push(BigRational::zero());
        }
        coefficients.push(BigRational::one());
        self.matrix.push(coefficients);
        self.rhs.push(rhs);
        self.objective.push(BigRational::zero());
        self.integer.push(integer);
        Ok(())
    }
}

pub(super) fn check_dimensions(
    variables: usize,
    constraints: usize,
    limits: LinearProgramLimits,
) -> Result<(), LinearProgramError> {
    for (resource, count, limit) in [
        (
            LinearProgramResource::Variables,
            variables,
            limits.max_variables,
        ),
        (
            LinearProgramResource::Constraints,
            constraints,
            limits.max_constraints,
        ),
    ] {
        if count > limit {
            return Err(LinearProgramError::ResourceLimit {
                resource,
                limit: u64::try_from(limit).unwrap_or(u64::MAX),
            });
        }
    }
    let cells = variables
        .checked_add(constraints)
        .and_then(|n| n.checked_add(1))
        .and_then(|n| n.checked_mul(constraints));
    if cells.is_none_or(|cells| cells > limits.max_tableau_cells) {
        return Err(LinearProgramError::ResourceLimit {
            resource: LinearProgramResource::TableauCells,
            limit: u64::try_from(limits.max_tableau_cells).unwrap_or(u64::MAX),
        });
    }
    Ok(())
}

pub(super) fn checked(
    value: BigRational,
    limits: LinearProgramLimits,
) -> Result<BigRational, LinearProgramError> {
    check_coefficient(&value, limits)?;
    Ok(value)
}

pub(super) fn check_coefficient(
    value: &BigRational,
    limits: LinearProgramLimits,
) -> Result<(), LinearProgramError> {
    if value.numer().bits().max(value.denom().bits()) > limits.max_coefficient_bits {
        return Err(LinearProgramError::ResourceLimit {
            resource: LinearProgramResource::CoefficientBits,
            limit: limits.max_coefficient_bits,
        });
    }
    Ok(())
}

pub(super) fn dot(
    a: &[BigRational],
    b: &[BigRational],
    limits: LinearProgramLimits,
) -> Result<BigRational, LinearProgramError> {
    a.iter()
        .zip(b)
        .try_fold(BigRational::zero(), |sum, (a, b)| {
            checked(sum + a * b, limits)
        })
}

pub(super) fn denominator_lcm<'a>(
    values: impl IntoIterator<Item = &'a BigRational>,
    limits: LinearProgramLimits,
) -> Result<BigRational, LinearProgramError> {
    let mut lcm = BigInt::one();
    for value in values {
        let denominator = value.denom();
        let (mut a, mut b) = (denominator.clone(), &lcm % denominator);
        while !b.is_zero() {
            let remainder = &a % &b;
            a = b;
            b = remainder;
        }
        lcm = checked(BigRational::from_integer((lcm / a) * denominator), limits)?.to_integer();
    }
    Ok(BigRational::from_integer(lcm))
}

pub(super) fn feasible(
    root: &Relaxation,
    point: &[BigRational],
    limits: LinearProgramLimits,
) -> Result<bool, LinearProgramError> {
    if point.len() != root.objective.len()
        || point.iter().any(Signed::is_negative)
        || root.fractional_variable(point).is_some()
    {
        return Ok(false);
    }
    for (row, rhs) in root.matrix.iter().zip(&root.rhs) {
        if dot(row, point, limits)? != *rhs {
            return Ok(false);
        }
    }
    Ok(true)
}
