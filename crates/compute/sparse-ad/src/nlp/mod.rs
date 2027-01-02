//! Sparse, infeasible-start, primal–dual interior-point optimization.

use std::collections::BTreeMap;

use symrs_core::Symbol;
use thiserror::Error;

use crate::ad::SparseAdError;
use crate::kkt::{KktError, NlpProblem};

mod expression;
mod linear;
mod model;
mod numeric;
mod ordering;
#[cfg(test)]
mod scaling;
mod symmetric;

pub use numeric::{CooMatrix, CsrMatrix, NlpEvaluator, SparseMatrixEvaluator};

use model::{Evaluation, Model, Point, Trial};

/// Stopping criteria for the local first-order solver.
#[derive(Clone, Copy, Debug)]
pub struct NlpOptions {
    /// Absolute tolerance on each unperturbed KKT residual infinity norm.
    pub tolerance: f64,
    /// Maximum number of accepted Newton steps (zero only evaluates the start).
    pub max_iterations: usize,
}

impl Default for NlpOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-8,
            max_iterations: 200,
        }
    }
}

/// Why the solver returned its final iterate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NlpStatus {
    /// All first-order residuals satisfy the requested tolerance.
    Converged,
    /// The budget of accepted Newton steps was exhausted.
    IterationLimit,
    /// The sparse Newton system could not be solved within its numeric and fill limits.
    LinearSolveFailed,
    /// No sufficiently decreasing, evaluable interior step was found.
    LineSearchFailed,
}

/// Infinity norms of the unperturbed KKT equations at the returned point.
#[derive(Clone, Copy, Debug)]
pub struct KktResiduals {
    /// `∇f + Dhᵀλ + Dgᵀz`.
    pub stationarity: f64,
    /// `h(x)`.
    pub equality: f64,
    /// `g(x) + s`. The positive slack means this also bounds inequality violation.
    pub inequality: f64,
    /// `s ⊙ z`.
    pub complementarity: f64,
}

/// Final primal and dual iterate, in the order of the problem declarations.
#[derive(Clone, Debug)]
pub struct NlpSolution {
    /// Decision variables in declaration order.
    pub primal: Vec<f64>,
    /// Equality multipliers in equality order, with unrestricted sign.
    pub equality_multipliers: Vec<f64>,
    /// Positive inequality multipliers in inequality order, for `g(x) <= 0`.
    pub inequality_multipliers: Vec<f64>,
    /// Positive slacks in inequality order.
    pub slacks: Vec<f64>,
    /// Value of the original objective, without the barrier.
    pub objective: f64,
    /// Termination status; only `Converged` asserts first-order accuracy.
    pub status: NlpStatus,
    /// Number of accepted Newton steps.
    pub iterations: usize,
    /// Final unperturbed KKT residual norms.
    pub residuals: KktResiduals,
}

/// Invalid solver input or failure to construct or evaluate its initial model.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum NlpError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("initial point has length {actual}; expected {expected}")]
    InitialShape { expected: usize, actual: usize },
    #[error("initial coordinate {0} is not finite")]
    NonfiniteInitial(usize),
    #[error("the KKT tolerance must be positive and finite")]
    InvalidTolerance,
    #[error("missing numerical value for parameter {0:?}")]
    MissingParameter(Symbol),
    #[error("symbol {0:?} is not a fixed parameter of the problem")]
    UnexpectedParameter(Symbol),
    #[error("parameter {0:?} is not finite")]
    NonfiniteParameter(Symbol),
    #[error("unsupported numerical expression: {0}")]
    UnsupportedExpression(String),
    #[error("numerical expression program exceeds {0} instructions")]
    EvaluationLimit(usize),
    #[error(
        "the initial point is outside the finite numerical domain of the problem or its derivatives"
    )]
    InitialEvaluation,
    #[error("{input} has length {actual}; expected {expected}")]
    EvaluationShape {
        input: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("{input} entry {index} is not finite")]
    NonfiniteInput { input: &'static str, index: usize },
    #[error("point is outside the finite numerical domain of {0}")]
    EvaluationDomain(&'static str),
    #[error(transparent)]
    Kkt(#[from] KktError),
    #[error(transparent)]
    Differentiation(#[from] SparseAdError),
}

/// Finds a local first-order KKT point of a smooth minimization problem in `f64`.
///
/// `initial` follows decision declaration order and may violate constraints,
/// but must be in the finite real domain of the objective, constraints and
/// their derivatives. Bind every remaining symbol in `parameters`. Bounds
/// on decisions must be included among the `g(x) <= 0` inequalities.
/// Convergence is not a certificate of a local or global minimum.
///
/// # Errors
/// Returns an error for invalid inputs, unsupported symbolic or numerical
/// expressions, or non-finite initial evaluation. Algorithmic termination
/// (including unsuccessful termination) is returned in `NlpSolution::status`.
pub fn solve(
    problem: &NlpProblem,
    initial: &[f64],
    parameters: &BTreeMap<Symbol, f64>,
    options: &NlpOptions,
) -> Result<NlpSolution, NlpError> {
    if initial.len() != problem.variables().len() {
        return Err(NlpError::InitialShape {
            expected: problem.variables().len(),
            actual: initial.len(),
        });
    }
    if let Some(index) = initial.iter().position(|x| !x.is_finite()) {
        return Err(NlpError::NonfiniteInitial(index));
    }
    if !options.tolerance.is_finite() || options.tolerance <= 0.0 {
        return Err(NlpError::InvalidTolerance);
    }
    symrs_core::check_cancelled()?;
    let model = Model::new(problem, parameters)?;
    let (point, evaluation) = model
        .initialize(initial)
        .ok_or(NlpError::InitialEvaluation)?;
    optimize(&model, point, evaluation, options)
}

fn optimize(
    model: &Model,
    mut point: Point,
    mut evaluation: Evaluation,
    options: &NlpOptions,
) -> Result<NlpSolution, NlpError> {
    let minimum_barrier = options.tolerance * 0.1;
    let mut barrier = point.initial_barrier();
    let mut iterations = 0;
    let mut workspace = None;
    let (status, residuals) = loop {
        symrs_core::check_cancelled()?;
        let residuals = evaluation.residuals();
        if residuals.max() <= options.tolerance {
            break (NlpStatus::Converged, residuals);
        }
        if iterations == options.max_iterations {
            break (NlpStatus::IterationLimit, residuals);
        }
        if barrier > minimum_barrier && evaluation.barrier_residual_max(barrier) <= 0.5 * barrier {
            barrier = (0.2 * barrier).min(barrier.powf(1.5)).max(minimum_barrier);
        }
        let (newton, trial) = workspace
            .get_or_insert_with(|| (model.newton(&point), model.trial(&point, &evaluation)));
        let Some(direction) = newton.direction(&point, &evaluation, barrier) else {
            break (NlpStatus::LinearSolveFailed, residuals);
        };
        if !backtrack(&point, &evaluation, direction, barrier, trial)? {
            break (NlpStatus::LineSearchFailed, residuals);
        }
        trial.accept(&mut point, &mut evaluation);
        iterations += 1;
    };
    Ok(point.into_solution(evaluation.objective(), status, iterations, residuals))
}

fn backtrack(
    point: &Point,
    evaluation: &Evaluation,
    direction: &Point,
    barrier: f64,
    workspace: &mut Trial<'_>,
) -> Result<bool, symrs_core::Cancelled> {
    const SUFFICIENT_DECREASE: f64 = 1e-4;
    const MAX_BACKTRACKS: usize = 40;
    let feasibility = evaluation.feasibility();
    let slope = evaluation.barrier_slope(point, direction, barrier);
    let mut penalty = 1.0 + point.dual_norm().max(direction.dual_norm());
    if slope > 0.0 && feasibility > 0.0 {
        penalty = penalty.max(2.0 * (slope / feasibility));
    }
    let merit_slope = (-penalty).mul_add(feasibility, slope);
    if !merit_slope.is_finite() {
        return Ok(false);
    }
    let objective = evaluation.objective();
    let log_slacks = point.log_slacks();
    let roundoff = 8.0
        * f64::EPSILON
        * (objective.abs() + (barrier * log_slacks).abs() + penalty * feasibility);
    // The full residual norm matters only for dual-only steps near roundoff.
    let mut residual = None;
    let mut step = point.interior_step(direction);
    for _ in 0..MAX_BACKTRACKS {
        symrs_core::check_cancelled()?;
        if let Some((next, trial)) = workspace.evaluate(point, direction, step) {
            let cost_change =
                trial.objective() - objective - barrier * (next.log_slacks() - log_slacks);
            let merit_change = penalty.mul_add(trial.feasibility() - feasibility, cost_change);
            let target = SUFFICIENT_DECREASE * step * merit_slope;
            // A dual-only correction can leave the primal merit unchanged. In
            // that case require decrease of the perturbed KKT residual instead.
            let dual_progress = target.abs() <= roundoff && merit_change <= roundoff && {
                let (scale, reference) = *residual.get_or_insert_with(|| {
                    let scale = evaluation.barrier_residual_max(barrier);
                    (scale, evaluation.merit(barrier, scale))
                });
                trial.merit(barrier, scale) < reference
            };
            if merit_change.is_finite()
                && ((target < 0.0 && merit_change <= target) || dual_progress)
            {
                return Ok(true);
            }
        }
        step *= 0.5;
    }
    Ok(false)
}

impl KktResiduals {
    fn max(self) -> f64 {
        self.stationarity
            .max(self.equality)
            .max(self.inequality)
            .max(self.complementarity)
    }
}
