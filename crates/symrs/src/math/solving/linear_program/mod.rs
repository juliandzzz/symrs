//! Exact rational simplex for standard-form maximization problems.
//!
//! The supported model is maximize c·x subject to A·x = b and x >= 0, with all
//! data in Q. Two-phase fraction-free revised simplex uses steepest-edge / Devex
//! pricing with automatic Bland anti-cycling fallback and returns exact primal/dual,
//! Farkas, or improving-ray certificates. All feasibility, ratio, and optimality
//! decisions use exact rational/integer arithmetic.

pub mod external;
mod simplex;
pub mod solver_process;
#[cfg(test)]
mod tests;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use thiserror::Error;

/// Optional work limits for exact standard-form linear programming.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinearProgramLimits {
    /// Maximum number of nonnegative decision variables.
    pub max_variables: usize,
    /// Maximum number of equality constraints.
    pub max_constraints: usize,
    /// Maximum number of tableau pivots, including phase-I cleanup pivots.
    pub max_pivots: usize,
    /// Maximum tableau scalar count.
    pub max_tableau_cells: usize,
    /// Maximum numerator or denominator bit length of exact rationals.
    pub max_coefficient_bits: u64,
}

impl Default for LinearProgramLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl LinearProgramLimits {
    /// Removes configured resource ceilings; cancellation and checked arithmetic still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_variables: usize::MAX,
            max_constraints: usize::MAX,
            max_pivots: usize::MAX,
            max_tableau_cells: usize::MAX,
            max_coefficient_bits: u64::MAX,
        }
    }

    /// Sets the maximum number of nonnegative decision variables.
    #[must_use]
    pub const fn with_max_variables(mut self, limit: usize) -> Self {
        self.max_variables = limit;
        self
    }

    /// Sets the maximum number of equality constraints.
    #[must_use]
    pub const fn with_max_constraints(mut self, limit: usize) -> Self {
        self.max_constraints = limit;
        self
    }

    /// Sets the maximum number of pivots across both phases and artificial-basis cleanup.
    #[must_use]
    pub const fn with_max_pivots(mut self, limit: usize) -> Self {
        self.max_pivots = limit;
        self
    }

    /// Sets the maximum number of tableau entries, including artificial columns and the right-hand side.
    #[must_use]
    pub const fn with_max_tableau_cells(mut self, limit: usize) -> Self {
        self.max_tableau_cells = limit;
        self
    }

    /// Sets the maximum number of bits per numerator or denominator.
    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, limit: u64) -> Self {
        self.max_coefficient_bits = limit;
        self
    }

    /// Checks standard-form LP dimensions without allocating a tableau.
    /// Count all decision and slack variables in `variables`; each equality
    /// in `constraints` contributes one artificial column and one row.
    ///
    /// # Errors
    /// Returns [`LinearProgramError::ResourceLimit`] if either dimension or the
    /// tableau exceeds its budget, overflows, or cannot be addressed in memory.
    pub fn check_dimensions(
        self,
        variables: usize,
        constraints: usize,
    ) -> Result<(), LinearProgramError> {
        if variables > self.max_variables
            || std::alloc::Layout::array::<BigRational>(variables).is_err()
        {
            return Err(resource_error(
                LinearProgramResource::Variables,
                self.max_variables,
            ));
        }
        if constraints > self.max_constraints {
            return Err(resource_error(
                LinearProgramResource::Constraints,
                self.max_constraints,
            ));
        }
        let cells = variables
            .checked_add(constraints)
            .and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_mul(constraints));
        if cells.is_none_or(|n| {
            n > self.max_tableau_cells || std::alloc::Layout::array::<BigRational>(n).is_err()
        }) {
            return Err(resource_error(
                LinearProgramResource::TableauCells,
                self.max_tableau_cells,
            ));
        }
        Ok(())
    }
}

/// A resource bound that stopped an exact simplex computation.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum LinearProgramResource {
    /// Too many decision variables were supplied.
    #[error("decision variable count")]
    Variables,
    /// Too many equality constraints were supplied.
    #[error("constraint count")]
    Constraints,
    /// The exact tableau exceeded its scalar-cell bound.
    #[error("tableau cell count")]
    TableauCells,
    /// Simplex exceeded its pivot bound.
    #[error("simplex pivot count")]
    Pivots,
    /// An exact rational exceeded its numerator or denominator bit bound.
    #[error("coefficient bit length")]
    CoefficientBits,
}

/// Errors raised by model construction, exact simplex, or certificate checks.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum LinearProgramError {
    /// The caller requested cancellation or a deadline expired.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// The number of right-hand-side entries differs from the matrix row count.
    #[error("right-hand-side length does not match the constraint count")]
    ConstraintCountMismatch,
    /// A constraint row has a different coefficient count than the objective.
    #[error("constraint row {row} has {actual} coefficients; expected {expected}")]
    RaggedConstraint {
        /// Zero-based row index.
        row: usize,
        /// Expected row length.
        expected: usize,
        /// Actual row length.
        actual: usize,
    },
    /// A caller-supplied warm-start basis is invalid for the model.
    #[error("invalid initial basis: {0}")]
    InvalidInitialBasis(&'static str),
    /// Exact work exceeded a caller-selected finite bound.
    #[error("linear program exceeded the {resource} resource limit ({limit})")]
    ResourceLimit {
        /// The exhausted resource.
        resource: LinearProgramResource,
        /// Configured maximum for that resource.
        limit: u64,
    },
    /// An exact tableau or certificate invariant failed.
    #[error("linear-program invariant failed: {0}")]
    InvariantViolation(&'static str),
}

/// A standard-form exact rational maximization problem.
///
/// The stored model is maximize objective·x subject to matrix·x = rhs and each
/// x component nonnegative. Inequalities, free variables, and minimization must
/// be transformed by the caller into this form.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StandardFormLinearProgram {
    pub(super) matrix: Vec<Vec<BigRational>>,
    pub(super) rhs: Vec<BigRational>,
    pub(super) objective: Vec<BigRational>,
}

/// A finite objective upper-bound certificate supplied by a dual vector.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BoundednessCertificate {
    /// Exact unrestricted multipliers for the equality constraints.
    pub dual_multipliers: Vec<BigRational>,
    /// Exact upper bound bᵀy for every feasible objective value.
    pub objective_upper_bound: BigRational,
}

/// A primal/dual certificate proving exact optimality.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimalityCertificate {
    /// Exact nonnegative primal solution x.
    pub primal: Vec<BigRational>,
    /// Exact objective value cᵀx.
    pub objective_value: BigRational,
    /// A dual upper-bound certificate matching the primal objective.
    pub boundedness: BoundednessCertificate,
}

/// A Farkas certificate proving that no nonnegative solution exists.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InfeasibilityCertificate {
    /// Exact unrestricted multipliers y with Aᵀy>=0 and bᵀy<0.
    pub multipliers: Vec<BigRational>,
}

/// A feasible point and improving nonnegative recession direction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UnboundednessCertificate {
    /// Exact feasible point x₀ satisfying A·x₀=b and x₀>=0.
    pub feasible_point: Vec<BigRational>,
    /// Exact direction d with A·d=0, d>=0, and c·d>0.
    pub improving_ray: Vec<BigRational>,
    /// c·x₀, included for independent certificate inspection.
    pub initial_objective: BigRational,
    /// c·d, the strictly positive objective increase per ray unit.
    pub objective_improvement: BigRational,
}

/// Exact status and its independently checkable certificate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LinearProgramOutcome {
    /// A primal point and matching dual bound prove an attained finite optimum.
    Optimal(OptimalityCertificate),
    /// A Farkas vector proves infeasibility of A·x=b, x>=0.
    Infeasible(InfeasibilityCertificate),
    /// A feasible point and improving ray prove an unbounded maximum.
    Unbounded(UnboundednessCertificate),
}

impl StandardFormLinearProgram {
    /// Constructs a standard-form maximization problem over Q.
    ///
    /// # Errors
    /// Returns ConstraintCountMismatch or RaggedConstraint for inconsistent
    /// dimensions. Resource limits are checked when solving or verifying.
    pub fn new(
        matrix: Vec<Vec<BigRational>>,
        rhs: Vec<BigRational>,
        objective: Vec<BigRational>,
    ) -> Result<Self, LinearProgramError> {
        if rhs.len() != matrix.len() {
            return Err(LinearProgramError::ConstraintCountMismatch);
        }
        for (row, coefficients) in matrix.iter().enumerate() {
            if coefficients.len() != objective.len() {
                return Err(LinearProgramError::RaggedConstraint {
                    row,
                    expected: objective.len(),
                    actual: coefficients.len(),
                });
            }
        }
        Ok(Self {
            matrix,
            rhs,
            objective,
        })
    }

    /// Returns the number of nonnegative decision variables.
    #[must_use]
    pub fn variable_count(&self) -> usize {
        self.objective.len()
    }

    /// Returns the number of equality constraints.
    #[must_use]
    pub fn constraint_count(&self) -> usize {
        self.rhs.len()
    }

    /// Solves using the default finite limits.
    ///
    /// # Errors
    /// Returns ResourceLimit when the tableau, coefficient, dimension, or pivot
    /// limits are exceeded; InvariantViolation signals an internal certificate
    /// or simplex invariant failure.
    pub fn solve(&self) -> Result<LinearProgramOutcome, LinearProgramError> {
        self.solve_with_limits(LinearProgramLimits::default())
    }

    /// Solves using caller-selected finite limits.
    pub fn solve_with_limits(
        &self,
        limits: LinearProgramLimits,
    ) -> Result<LinearProgramOutcome, LinearProgramError> {
        Ok(self.solve_with_basis_info(None, limits)?.0)
    }

    /// Solves using a caller-supplied warm-start basis (zero-based decision-variable
    /// column indices) and caller-selected finite limits.
    ///
    /// # Errors
    /// Returns `InvalidInitialBasis` if any index is out of range, duplicated, or
    /// exceeds the constraint count; otherwise the same errors as [`Self::solve_with_limits`].
    pub fn solve_with_initial_basis(
        &self,
        initial_basis: &[usize],
        limits: LinearProgramLimits,
    ) -> Result<LinearProgramOutcome, LinearProgramError> {
        Ok(self.solve_with_basis_info(Some(initial_basis), limits)?.0)
    }

    /// Solves with an optional warm-start basis and limits, also returning the
    /// optimal basic decision-variable column indices (empty unless optimal).
    pub fn solve_with_basis_info(
        &self,
        initial_basis: Option<&[usize]>,
        limits: LinearProgramLimits,
    ) -> Result<(LinearProgramOutcome, Vec<usize>), LinearProgramError> {
        self.check_limits(limits)?;
        if let Some(hint) = initial_basis {
            simplex::validate_initial_basis(hint, self.variable_count(), self.constraint_count())?;
        }
        self.solve_ordered(initial_basis, limits)
    }

    // A public basis has at most m columns. Oracle rankings may include all n,
    // since the installer skips dependent columns until it reaches full rank.
    fn solve_ordered(
        &self,
        initial_basis: Option<&[usize]>,
        limits: LinearProgramLimits,
    ) -> Result<(LinearProgramOutcome, Vec<usize>), LinearProgramError> {
        let raw = simplex::solve_raw(
            &self.matrix,
            &self.rhs,
            &self.objective,
            initial_basis,
            limits,
        )?;
        let (outcome, basis, err_msg) = match raw {
            simplex::RawSimplexResult::Optimal {
                primal,
                dual,
                basis,
            } => {
                let objective_value = dot(&self.objective, &primal, limits)?;
                let boundedness = self.certify_objective_bound_with_limits(&dual, limits)?;
                (
                    LinearProgramOutcome::Optimal(OptimalityCertificate {
                        primal,
                        objective_value,
                        boundedness,
                    }),
                    basis,
                    "simplex result failed exact certificate verification",
                )
            }
            simplex::RawSimplexResult::Infeasible { multipliers } => (
                LinearProgramOutcome::Infeasible(InfeasibilityCertificate { multipliers }),
                Vec::new(),
                "phase-I Farkas vector failed exact verification",
            ),
            simplex::RawSimplexResult::Unbounded {
                feasible_point,
                improving_ray,
            } => {
                let initial_objective = dot(&self.objective, &feasible_point, limits)?;
                let objective_improvement = dot(&self.objective, &improving_ray, limits)?;
                (
                    LinearProgramOutcome::Unbounded(UnboundednessCertificate {
                        feasible_point,
                        improving_ray,
                        initial_objective,
                        objective_improvement,
                    }),
                    Vec::new(),
                    "simplex result failed exact certificate verification",
                )
            }
        };
        if !self.verify_outcome_with_limits(&outcome, limits)? {
            return Err(LinearProgramError::InvariantViolation(err_msg));
        }
        Ok((outcome, basis))
    }

    /// Checks a dual vector and returns the exact finite objective upper bound.
    ///
    /// For every feasible x, A·x=b, x>=0 and Aᵀy>=c imply c·x<=b·y. This is a
    /// boundedness certificate; primal feasibility is required separately to
    /// establish that the LP has a nonempty feasible set.
    ///
    /// # Errors
    /// Returns ResourceLimit for oversized exact arithmetic and InvariantViolation
    /// if the vector has the wrong dimension or is not dual feasible.
    pub fn certify_objective_bound(
        &self,
        dual_multipliers: &[BigRational],
    ) -> Result<BoundednessCertificate, LinearProgramError> {
        self.certify_objective_bound_with_limits(dual_multipliers, LinearProgramLimits::default())
    }

    /// Checks a dual vector with caller-selected finite arithmetic limits.
    pub fn certify_objective_bound_with_limits(
        &self,
        dual_multipliers: &[BigRational],
        limits: LinearProgramLimits,
    ) -> Result<BoundednessCertificate, LinearProgramError> {
        self.check_limits(limits)?;
        if dual_multipliers.len() != self.constraint_count() {
            return Err(LinearProgramError::InvariantViolation(
                "dual certificate has the wrong dimension",
            ));
        }
        for (column, objective) in self.objective.iter().enumerate() {
            crate::check_cancelled()?;
            let mut dual_column = BigRational::zero();
            for (row, multiplier) in dual_multipliers.iter().enumerate() {
                if multiplier.is_zero() || self.matrix[row][column].is_zero() {
                    continue;
                }
                dual_column += &self.matrix[row][column] * multiplier;
                check_rational(&dual_column, limits)?;
            }
            if dual_column < *objective {
                return Err(LinearProgramError::InvariantViolation(
                    "dual vector does not bound every decision variable",
                ));
            }
        }
        let upper_bound = dot(&self.rhs, dual_multipliers, limits)?;
        Ok(BoundednessCertificate {
            dual_multipliers: dual_multipliers.to_vec(),
            objective_upper_bound: upper_bound,
        })
    }

    /// Verifies an Optimal, Infeasible, or Unbounded exact certificate.
    #[must_use]
    pub fn verify_outcome(&self, outcome: &LinearProgramOutcome) -> bool {
        self.verify_outcome_with_limits(outcome, LinearProgramLimits::default())
            .unwrap_or(false)
    }

    /// Verifies a certificate with caller-selected finite arithmetic limits.
    pub fn verify_outcome_with_limits(
        &self,
        outcome: &LinearProgramOutcome,
        limits: LinearProgramLimits,
    ) -> Result<bool, LinearProgramError> {
        self.check_limits(limits)?;
        match outcome {
            LinearProgramOutcome::Optimal(certificate) => {
                if certificate.primal.len() != self.variable_count()
                    || certificate.boundedness.dual_multipliers.len() != self.constraint_count()
                {
                    return Ok(false);
                }
                if certificate.primal.iter().any(Signed::is_negative) {
                    return Ok(false);
                }
                for (row, rhs) in self.matrix.iter().zip(&self.rhs) {
                    if dot(row, &certificate.primal, limits)? != *rhs {
                        return Ok(false);
                    }
                }
                let primal_value = dot(&self.objective, &certificate.primal, limits)?;
                let bounded = self.certify_objective_bound_with_limits(
                    &certificate.boundedness.dual_multipliers,
                    limits,
                );
                match bounded {
                    Ok(bound) => Ok(primal_value == certificate.objective_value
                        && bound.objective_upper_bound == certificate.objective_value
                        && bound == certificate.boundedness),
                    Err(LinearProgramError::InvariantViolation(_)) => Ok(false),
                    Err(error) => Err(error),
                }
            }
            LinearProgramOutcome::Infeasible(certificate) => {
                if certificate.multipliers.len() != self.constraint_count() {
                    return Ok(false);
                }
                let mut dual_columns = vec![BigRational::zero(); self.variable_count()];
                for (row, multiplier) in self.matrix.iter().zip(&certificate.multipliers) {
                    crate::check_cancelled()?;
                    for (value, coefficient) in dual_columns.iter_mut().zip(row) {
                        *value += coefficient * multiplier;
                        check_rational(value, limits)?;
                    }
                }
                if dual_columns.iter().any(Signed::is_negative) {
                    return Ok(false);
                }
                Ok(dot(&self.rhs, &certificate.multipliers, limits)?.is_negative())
            }
            LinearProgramOutcome::Unbounded(certificate) => {
                if certificate.feasible_point.len() != self.variable_count()
                    || certificate.improving_ray.len() != self.variable_count()
                    || certificate.feasible_point.iter().any(Signed::is_negative)
                    || certificate.improving_ray.iter().any(Signed::is_negative)
                {
                    return Ok(false);
                }
                for (row, rhs) in self.matrix.iter().zip(&self.rhs) {
                    if dot(row, &certificate.feasible_point, limits)? != *rhs
                        || !dot(row, &certificate.improving_ray, limits)?.is_zero()
                    {
                        return Ok(false);
                    }
                }
                let objective_at_point = dot(&self.objective, &certificate.feasible_point, limits)?;
                let improvement = dot(&self.objective, &certificate.improving_ray, limits)?;
                Ok(objective_at_point == certificate.initial_objective
                    && improvement == certificate.objective_improvement
                    && improvement.is_positive())
            }
        }
    }

    pub(super) fn check_limits(
        &self,
        limits: LinearProgramLimits,
    ) -> Result<(), LinearProgramError> {
        crate::check_cancelled()?;
        limits.check_dimensions(self.variable_count(), self.constraint_count())?;
        for value in self
            .matrix
            .iter()
            .flatten()
            .chain(&self.rhs)
            .chain(&self.objective)
        {
            crate::check_cancelled()?;
            check_rational(value, limits)?;
        }
        Ok(())
    }
}

pub(super) fn dot(
    left: &[BigRational],
    right: &[BigRational],
    limits: LinearProgramLimits,
) -> Result<BigRational, LinearProgramError> {
    if left.len() != right.len() {
        return Err(LinearProgramError::InvariantViolation(
            "dot-product vectors have different lengths",
        ));
    }
    let mut result = BigRational::zero();
    for (left, right) in left.iter().zip(right) {
        crate::check_cancelled()?;
        if left.is_zero() || right.is_zero() {
            continue;
        }
        result += left * right;
        check_rational(&result, limits)?;
    }
    Ok(result)
}

pub(super) fn check_rational(
    value: &BigRational,
    limits: LinearProgramLimits,
) -> Result<(), LinearProgramError> {
    if value.numer().bits() > limits.max_coefficient_bits
        || value.denom().bits() > limits.max_coefficient_bits
    {
        Err(LinearProgramError::ResourceLimit {
            resource: LinearProgramResource::CoefficientBits,
            limit: limits.max_coefficient_bits,
        })
    } else {
        Ok(())
    }
}

pub(super) fn resource_error(resource: LinearProgramResource, limit: usize) -> LinearProgramError {
    LinearProgramError::ResourceLimit {
        resource,
        limit: as_limit(limit),
    }
}

pub(super) fn as_limit(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}
