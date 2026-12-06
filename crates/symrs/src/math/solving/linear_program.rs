//! Exact rational simplex for standard-form maximization problems.
//!
//! The supported model is maximize c·x subject to A·x = b and x >= 0, with all
//! data in Q. Two-phase simplex uses Bland's rule and returns exact primal/dual,
//! Farkas, or improving-ray certificates. No floating-point arithmetic occurs.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

/// Finite work limits for exact standard-form linear programming.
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
        Self {
            max_variables: 64,
            max_constraints: 128,
            max_pivots: 20_000,
            max_tableau_cells: 32_768,
            max_coefficient_bits: 8_192,
        }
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
    /// Bland simplex exceeded its pivot bound.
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
    matrix: Vec<Vec<BigRational>>,
    rhs: Vec<BigRational>,
    objective: Vec<BigRational>,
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
        self.check_limits(limits)?;
        let variable_count = self.variable_count();
        let constraint_count = self.constraint_count();
        let total_columns = variable_count.checked_add(constraint_count).ok_or(
            LinearProgramError::ResourceLimit {
                resource: LinearProgramResource::TableauCells,
                limit: as_limit(limits.max_tableau_cells),
            },
        )?;
        let mut signs = vec![1_i8; constraint_count];
        let mut rows = Vec::with_capacity(constraint_count);
        let mut rhs = Vec::with_capacity(constraint_count);
        for (index, row) in self.matrix.iter().enumerate() {
            let flip = self.rhs[index].is_negative();
            signs[index] = if flip { -1 } else { 1 };
            let factor = if flip {
                -BigRational::one()
            } else {
                BigRational::one()
            };
            let mut tableau_row = vec![BigRational::zero(); total_columns];
            for (column, coefficient) in row.iter().enumerate() {
                tableau_row[column] = coefficient * &factor;
                check_rational(&tableau_row[column], limits)?;
            }
            tableau_row[variable_count + index] = BigRational::one();
            rows.push(tableau_row);
            rhs.push(&self.rhs[index] * factor);
        }

        let basis = (variable_count..total_columns).collect::<Vec<_>>();
        let mut tableau = Tableau {
            rows,
            rhs,
            basis,
            total_columns,
        };
        let mut phase_one_cost = vec![BigRational::zero(); total_columns];
        for cost in &mut phase_one_cost[variable_count..] {
            *cost = -BigRational::one();
        }

        let mut pivots = 0;
        match run_simplex(
            &mut tableau,
            &phase_one_cost,
            total_columns,
            limits,
            &mut pivots,
        )? {
            SimplexStop::Optimal => {}
            SimplexStop::Unbounded { .. } => {
                return Err(LinearProgramError::InvariantViolation(
                    "phase-I objective is unbounded",
                ));
            }
        }
        let phase_one_value = tableau.objective_value(&phase_one_cost, limits)?;
        if phase_one_value.is_positive() {
            return Err(LinearProgramError::InvariantViolation(
                "phase-I objective exceeded zero",
            ));
        }
        if phase_one_value.is_negative() {
            let normalized = tableau.dual_multipliers(
                &phase_one_cost,
                variable_count,
                constraint_count,
                limits,
            )?;
            let certificate = InfeasibilityCertificate {
                multipliers: undo_row_signs(normalized, &signs),
            };
            let outcome = LinearProgramOutcome::Infeasible(certificate);
            if !self.verify_outcome_with_limits(&outcome, limits)? {
                return Err(LinearProgramError::InvariantViolation(
                    "phase-I Farkas vector failed exact verification",
                ));
            }
            return Ok(outcome);
        }

        remove_artificial_basics(&mut tableau, variable_count, limits, &mut pivots)?;
        let mut phase_two_cost = self.objective.clone();
        phase_two_cost.resize(total_columns, BigRational::zero());
        let stop = run_simplex(
            &mut tableau,
            &phase_two_cost,
            variable_count,
            limits,
            &mut pivots,
        )?;
        let outcome = match stop {
            SimplexStop::Optimal => {
                let primal = tableau.primal_point(variable_count);
                let objective_value = dot(&self.objective, &primal, limits)?;
                let normalized = tableau.dual_multipliers(
                    &phase_two_cost,
                    variable_count,
                    constraint_count,
                    limits,
                )?;
                let dual = undo_row_signs(normalized, &signs);
                let boundedness = self.certify_objective_bound_with_limits(&dual, limits)?;
                LinearProgramOutcome::Optimal(OptimalityCertificate {
                    primal,
                    objective_value,
                    boundedness,
                })
            }
            SimplexStop::Unbounded { entering } => {
                let point = tableau.primal_point(variable_count);
                let direction = tableau.improving_ray(entering, variable_count, limits)?;
                let initial_objective = dot(&self.objective, &point, limits)?;
                let objective_improvement = dot(&self.objective, &direction, limits)?;
                LinearProgramOutcome::Unbounded(UnboundednessCertificate {
                    feasible_point: point,
                    improving_ray: direction,
                    initial_objective,
                    objective_improvement,
                })
            }
        };
        if !self.verify_outcome_with_limits(&outcome, limits)? {
            return Err(LinearProgramError::InvariantViolation(
                "simplex result failed exact certificate verification",
            ));
        }
        Ok(outcome)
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
            let mut dual_column = BigRational::zero();
            for (row, multiplier) in dual_multipliers.iter().enumerate() {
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

    fn check_limits(&self, limits: LinearProgramLimits) -> Result<(), LinearProgramError> {
        if self.variable_count() > limits.max_variables {
            return Err(resource_error(
                LinearProgramResource::Variables,
                limits.max_variables,
            ));
        }
        if self.constraint_count() > limits.max_constraints {
            return Err(resource_error(
                LinearProgramResource::Constraints,
                limits.max_constraints,
            ));
        }
        let cells = self
            .constraint_count()
            .checked_mul(
                self.variable_count()
                    .checked_add(self.constraint_count())
                    .and_then(|columns| columns.checked_add(1))
                    .ok_or_else(|| {
                        resource_error(
                            LinearProgramResource::TableauCells,
                            limits.max_tableau_cells,
                        )
                    })?,
            )
            .ok_or_else(|| {
                resource_error(
                    LinearProgramResource::TableauCells,
                    limits.max_tableau_cells,
                )
            })?;
        if cells > limits.max_tableau_cells {
            return Err(resource_error(
                LinearProgramResource::TableauCells,
                limits.max_tableau_cells,
            ));
        }
        for value in self
            .matrix
            .iter()
            .flatten()
            .chain(&self.rhs)
            .chain(&self.objective)
        {
            check_rational(value, limits)?;
        }
        Ok(())
    }
}

struct Tableau {
    rows: Vec<Vec<BigRational>>,
    rhs: Vec<BigRational>,
    basis: Vec<usize>,
    total_columns: usize,
}

impl Tableau {
    fn objective_value(
        &self,
        costs: &[BigRational],
        limits: LinearProgramLimits,
    ) -> Result<BigRational, LinearProgramError> {
        let mut value = BigRational::zero();
        for (row, basic) in self.rhs.iter().zip(&self.basis) {
            value += &costs[*basic] * row;
            check_rational(&value, limits)?;
        }
        Ok(value)
    }

    fn primal_point(&self, variable_count: usize) -> Vec<BigRational> {
        let mut point = vec![BigRational::zero(); variable_count];
        for (row, basic) in self.rhs.iter().zip(&self.basis) {
            if *basic < variable_count {
                point[*basic] = row.clone();
            }
        }
        point
    }

    fn dual_multipliers(
        &self,
        costs: &[BigRational],
        variable_count: usize,
        constraint_count: usize,
        limits: LinearProgramLimits,
    ) -> Result<Vec<BigRational>, LinearProgramError> {
        let mut dual = vec![BigRational::zero(); constraint_count];
        for (row, basic) in self.rows.iter().zip(&self.basis) {
            let basic_cost = &costs[*basic];
            for (index, multiplier) in dual.iter_mut().enumerate() {
                *multiplier += basic_cost * &row[variable_count + index];
                check_rational(multiplier, limits)?;
            }
        }
        Ok(dual)
    }

    fn improving_ray(
        &self,
        entering: usize,
        variable_count: usize,
        limits: LinearProgramLimits,
    ) -> Result<Vec<BigRational>, LinearProgramError> {
        let mut ray = vec![BigRational::zero(); variable_count];
        ray[entering] = BigRational::one();
        for (row, basic) in self.rows.iter().zip(&self.basis) {
            if *basic < variable_count {
                ray[*basic] = -&row[entering];
                check_rational(&ray[*basic], limits)?;
            }
        }
        Ok(ray)
    }

    fn pivot(
        &mut self,
        leaving_row: usize,
        entering_column: usize,
        limits: LinearProgramLimits,
        pivots: &mut usize,
    ) -> Result<(), LinearProgramError> {
        if *pivots >= limits.max_pivots {
            return Err(resource_error(
                LinearProgramResource::Pivots,
                limits.max_pivots,
            ));
        }
        let pivot = self.rows[leaving_row][entering_column].clone();
        if pivot.is_zero() {
            return Err(LinearProgramError::InvariantViolation(
                "zero pivot selected",
            ));
        }
        for value in &mut self.rows[leaving_row] {
            *value /= &pivot;
            check_rational(value, limits)?;
        }
        self.rhs[leaving_row] /= &pivot;
        check_rational(&self.rhs[leaving_row], limits)?;
        let pivot_row = self.rows[leaving_row].clone();
        let pivot_rhs = self.rhs[leaving_row].clone();
        for row_index in 0..self.rows.len() {
            if row_index == leaving_row {
                continue;
            }
            let factor = self.rows[row_index][entering_column].clone();
            if factor.is_zero() {
                continue;
            }
            for column in 0..self.total_columns {
                self.rows[row_index][column] -= &factor * &pivot_row[column];
                check_rational(&self.rows[row_index][column], limits)?;
            }
            self.rhs[row_index] -= &factor * &pivot_rhs;
            check_rational(&self.rhs[row_index], limits)?;
            if self.rhs[row_index].is_negative() {
                return Err(LinearProgramError::InvariantViolation(
                    "simplex pivot lost primal feasibility",
                ));
            }
        }
        self.basis[leaving_row] = entering_column;
        *pivots += 1;
        Ok(())
    }
}

enum SimplexStop {
    Optimal,
    Unbounded { entering: usize },
}

fn run_simplex(
    tableau: &mut Tableau,
    costs: &[BigRational],
    entering_limit: usize,
    limits: LinearProgramLimits,
    pivots: &mut usize,
) -> Result<SimplexStop, LinearProgramError> {
    loop {
        let mut entering = None;
        for column in 0..entering_limit {
            if tableau.basis.contains(&column) {
                continue;
            }
            let mut reduced_cost = costs[column].clone();
            for (row, basic) in tableau.rows.iter().zip(&tableau.basis) {
                reduced_cost -= &costs[*basic] * &row[column];
                check_rational(&reduced_cost, limits)?;
            }
            if reduced_cost.is_positive() {
                entering = Some(column);
                break;
            }
        }
        let Some(entering) = entering else {
            return Ok(SimplexStop::Optimal);
        };

        let mut leaving: Option<(usize, BigRational, usize)> = None;
        for (row_index, row) in tableau.rows.iter().enumerate() {
            let coefficient = &row[entering];
            if coefficient.is_positive() {
                let ratio = &tableau.rhs[row_index] / coefficient;
                check_rational(&ratio, limits)?;
                let candidate = (row_index, ratio, tableau.basis[row_index]);
                if leaving.as_ref().is_none_or(|current| {
                    candidate.1 < current.1 || (candidate.1 == current.1 && candidate.2 < current.2)
                }) {
                    leaving = Some(candidate);
                }
            }
        }
        let Some((leaving_row, _, _)) = leaving else {
            return Ok(SimplexStop::Unbounded { entering });
        };
        tableau.pivot(leaving_row, entering, limits, pivots)?;
    }
}

fn remove_artificial_basics(
    tableau: &mut Tableau,
    variable_count: usize,
    limits: LinearProgramLimits,
    pivots: &mut usize,
) -> Result<(), LinearProgramError> {
    let mut row_index = 0;
    while row_index < tableau.basis.len() {
        if tableau.basis[row_index] < variable_count {
            row_index += 1;
            continue;
        }
        if !tableau.rhs[row_index].is_zero() {
            return Err(LinearProgramError::InvariantViolation(
                "phase-I optimum retains a positive artificial variable",
            ));
        }
        let entering = (0..variable_count).find(|column| {
            !tableau.basis.contains(column) && !tableau.rows[row_index][*column].is_zero()
        });
        if let Some(entering) = entering {
            tableau.pivot(row_index, entering, limits, pivots)?;
            row_index += 1;
        } else {
            tableau.rows.remove(row_index);
            tableau.rhs.remove(row_index);
            tableau.basis.remove(row_index);
        }
    }
    Ok(())
}

fn undo_row_signs(mut normalized: Vec<BigRational>, signs: &[i8]) -> Vec<BigRational> {
    for (multiplier, sign) in normalized.iter_mut().zip(signs) {
        if *sign < 0 {
            *multiplier = -multiplier.clone();
        }
    }
    normalized
}

fn dot(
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
        result += left * right;
        check_rational(&result, limits)?;
    }
    Ok(result)
}

fn check_rational(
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

fn resource_error(resource: LinearProgramResource, limit: usize) -> LinearProgramError {
    LinearProgramError::ResourceLimit {
        resource,
        limit: as_limit(limit),
    }
}

fn as_limit(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigInt;

    fn q(value: i64) -> BigRational {
        BigRational::from_integer(BigInt::from(value))
    }

    fn lp(matrix: Vec<Vec<i64>>, rhs: Vec<i64>, objective: Vec<i64>) -> StandardFormLinearProgram {
        StandardFormLinearProgram::new(
            matrix
                .into_iter()
                .map(|row| row.into_iter().map(q).collect())
                .collect(),
            rhs.into_iter().map(q).collect(),
            objective.into_iter().map(q).collect(),
        )
        .expect("valid standard form")
    }

    #[test]
    fn exact_optimality_certificate_matches_primal_and_dual() {
        let problem = lp(
            vec![
                vec![1, 1, 1, 0, 0],
                vec![1, 0, 0, 1, 0],
                vec![0, 1, 0, 0, 1],
            ],
            vec![4, 2, 3],
            vec![3, 2, 0, 0, 0],
        );
        let outcome = problem.solve().expect("finite exact optimum");
        let LinearProgramOutcome::Optimal(certificate) = &outcome else {
            panic!("expected an optimum");
        };
        assert_eq!(certificate.objective_value, q(10));
        assert_eq!(certificate.primal[0], q(2));
        assert_eq!(certificate.primal[1], q(2));
        assert_eq!(certificate.boundedness.objective_upper_bound, q(10));
        assert!(problem.verify_outcome(&outcome));
    }

    #[test]
    fn infeasible_phase_one_returns_a_farkas_certificate() {
        let problem = lp(vec![vec![1], vec![1]], vec![0, 1], vec![1]);
        let outcome = problem.solve().expect("infeasibility is certified");
        assert!(matches!(outcome, LinearProgramOutcome::Infeasible(_)));
        assert!(problem.verify_outcome(&outcome));

        let negative_rhs = lp(vec![vec![1, 1]], vec![-1], vec![1, 0]);
        let outcome = negative_rhs
            .solve()
            .expect("nonnegative variables cannot satisfy a negative sum");
        assert!(matches!(outcome, LinearProgramOutcome::Infeasible(_)));
        assert!(negative_rhs.verify_outcome(&outcome));
    }

    #[test]
    fn unbounded_phase_two_returns_a_feasible_improving_ray() {
        let problem = lp(vec![vec![1, -1]], vec![0], vec![1, 1]);
        let outcome = problem.solve().expect("unboundedness is certified");
        let LinearProgramOutcome::Unbounded(certificate) = &outcome else {
            panic!("expected an improving ray");
        };
        assert_eq!(certificate.improving_ray, vec![q(1), q(1)]);
        assert!(problem.verify_outcome(&outcome));
    }

    #[test]
    fn negative_rhs_redundant_rows_and_bounded_objective_are_exact() {
        let problem = lp(vec![vec![-1, 0], vec![1, 0]], vec![-1, 1], vec![1, 0]);
        let outcome = problem.solve().expect("redundant rows are removed exactly");
        let LinearProgramOutcome::Optimal(certificate) = &outcome else {
            panic!("expected an optimum");
        };
        assert_eq!(certificate.objective_value, q(1));
        assert!(problem.verify_outcome(&outcome));

        let unbounded_region_bounded_objective = lp(vec![vec![1, 0]], vec![1], vec![-1, 0]);
        let outcome = unbounded_region_bounded_objective
            .solve()
            .expect("finite objective over an unbounded feasible set");
        let LinearProgramOutcome::Optimal(certificate) = &outcome else {
            panic!("a finite objective must be optimal");
        };
        assert_eq!(certificate.objective_value, q(-1));
        assert!(unbounded_region_bounded_objective.verify_outcome(&outcome));
    }

    #[test]
    fn empty_constraint_set_and_dimension_errors_are_typed() {
        let unconstrained = lp(vec![], vec![], vec![1]);
        let outcome = unconstrained.solve().expect("positive free ray");
        assert!(matches!(outcome, LinearProgramOutcome::Unbounded(_)));

        assert_eq!(
            StandardFormLinearProgram::new(vec![vec![q(1)]], vec![], vec![q(1)]),
            Err(LinearProgramError::ConstraintCountMismatch)
        );
        assert!(matches!(
            StandardFormLinearProgram::new(vec![vec![q(1), q(2)]], vec![q(1)], vec![q(1)]),
            Err(LinearProgramError::RaggedConstraint { .. })
        ));
    }

    #[test]
    fn pivot_limit_is_shared_across_phases() {
        let problem = lp(vec![vec![1, 1]], vec![1], vec![1, 2]);
        let result = problem.solve_with_limits(LinearProgramLimits {
            max_pivots: 1,
            ..LinearProgramLimits::default()
        });

        assert!(matches!(
            result,
            Err(LinearProgramError::ResourceLimit {
                resource: LinearProgramResource::Pivots,
                limit: 1
            })
        ));
    }

    #[test]
    fn degenerate_zero_rhs_pivots_preserve_exact_optimality() {
        let problem = lp(vec![vec![1, 0], vec![0, 1]], vec![0, 0], vec![1, 1]);
        let outcome = problem.solve().expect("degenerate exact optimum");
        let LinearProgramOutcome::Optimal(certificate) = &outcome else {
            panic!("expected an optimal certificate");
        };
        assert_eq!(certificate.primal, vec![q(0), q(0)]);
        assert_eq!(certificate.objective_value, q(0));
        assert!(problem.verify_outcome(&outcome));
    }
}
