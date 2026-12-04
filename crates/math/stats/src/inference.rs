//! Exact likelihood, estimation, and inference for symbolic statistical models.

mod exponential_family;
pub mod glm;
mod maximum_likelihood;
mod order_statistics;

use num_traits::ToPrimitive;
use symrs::math::is_exact_nonreal_gaussian;
use symrs::math::vector_calculus::{VectorCalculusError, hessian, jacobian};
use symrs::{
    Assumptions, Equation, ExprExt, PredicateDecision, SolveSet, SolveSetError, SymbolicExprMatrix,
    SymbolicMatrixError, solve_equation_set_with_assumptions,
};
use symrs_core::{DomainCondition, Expr, ExprError, Symbol};
use thiserror::Error;

pub use exponential_family::{SufficientFactorization, sufficient_factorization};
pub use maximum_likelihood::{
    LinearRegressionFit, bernoulli_mle, exponential_mle, gamma_rate_mle, linear_regression_mle,
    normal_mle, poisson_mle,
};
pub use order_statistics::{order_statistic_cdf, order_statistic_pdf};

use crate::ProbabilityError;
use crate::expressions::{add, int, mul, neg, nonnegative, real, sub, zero};

/// An inadmissible inference input or a failure of an exact symbolic operation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum InferenceError {
    #[error("inference requires a nonempty sample")]
    EmptySample,
    #[error("invalid inference dimension: {0}")]
    InvalidDimension(&'static str),
    #[error("invalid observation: {0}")]
    InvalidObservation(&'static str),
    #[error("the observation symbol cannot also denote a parameter")]
    ObservationIsParameter,
    #[error("the model expression is not real")]
    NonrealModel,
    #[error("the model domain condition is false: {0:?}")]
    DomainViolation(DomainCondition),
    #[error("the model expectation still depends on observation symbol {0}")]
    UnboundObservation(Symbol),
    #[error("the likelihood has no finite maximizer: {0}")]
    NoFiniteMaximum(&'static str),
    #[error("order statistic rank {rank} is outside 1..={sample_size}")]
    InvalidOrder { rank: u64, sample_size: u64 },
    #[error(transparent)]
    Probability(#[from] ProbabilityError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Derivative(#[from] VectorCalculusError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    ScoreSolver(#[from] SolveSetError),
}

/// Forms the iid log likelihood by substituting the observations and summing.
///
/// Supply the log density or log mass with its domain conditions, not the
/// density itself. The sample expressions must be independent of the model
/// parameters when the result is to be differentiated as a likelihood.
pub fn log_likelihood(
    log_density: &Expr,
    observation: &Symbol,
    sample: &[Expr],
) -> Result<Expr, InferenceError> {
    let terms = real_sample(sample)?
        .into_iter()
        .map(|value| {
            let term = log_density
                .subs([(observation, &value)])?
                .with_conditions(value.domain_conditions().iter().cloned());
            validate_model(&term)?;
            Ok(term)
        })
        .collect::<Result<Vec<_>, InferenceError>>()?;
    Ok(add(terms))
}

/// The gradient of a real log likelihood, as a column in parameter order.
pub fn score(
    likelihood: &Expr,
    parameters: &[Symbol],
) -> Result<SymbolicExprMatrix, InferenceError> {
    require_parameters(parameters)?;
    validate_model(likelihood)?;
    Ok(jacobian(std::slice::from_ref(likelihood), parameters)?.transpose()?)
}

/// Observed Fisher information: the negative Hessian of a log likelihood.
pub fn observed_fisher_information(
    likelihood: &Expr,
    parameters: &[Symbol],
) -> Result<SymbolicExprMatrix, InferenceError> {
    require_parameters(parameters)?;
    validate_model(likelihood)?;
    Ok(hessian(&neg(likelihood.clone()), parameters)?)
}

/// Expected Fisher information for an iid sample of the specified size.
///
/// `expectation` takes the exact expectation of each observed information
/// entry under the one-observation model (parameters held fixed). The caller
/// supplies the expectation operator for that model and is responsible for
/// the regularity conditions equating the expected negative Hessian and
/// Fisher information. Observation-dependent guards are passed to the
/// operator; they must hold almost surely or be handled by the model.
pub fn expected_fisher_information(
    log_density: &Expr,
    observation: &Symbol,
    parameters: &[Symbol],
    sample_size: usize,
    mut expectation: impl FnMut(&Expr) -> Result<Expr, InferenceError>,
) -> Result<SymbolicExprMatrix, InferenceError> {
    require_sample(sample_size)?;
    if parameters.contains(observation) {
        return Err(InferenceError::ObservationIsParameter);
    }
    let observed = observed_fisher_information(log_density, parameters)?;
    let conditions = observed.domain_conditions();
    let fixed = conditions
        .iter()
        .filter(|condition| !condition_mentions(condition, observation));
    let mut rows = Vec::with_capacity(observed.rows());
    for i in 0..observed.rows() {
        let mut row = Vec::with_capacity(observed.columns());
        for j in 0..observed.columns() {
            let integrand = observed
                .entry(i, j)?
                .with_conditions(conditions.iter().cloned());
            let value = expectation(&integrand)?;
            if value
                .free_symbols_iter()
                .any(|symbol| symbol == observation)
            {
                return Err(InferenceError::UnboundObservation(observation.clone()));
            }
            let value = mul([int(sample_size), value]).with_conditions(fixed.clone().cloned());
            validate_model(&value)?;
            row.push(value);
        }
        rows.push(row);
    }
    Ok(SymbolicExprMatrix::from_rows(rows)?)
}

/// The covariance lower bound `I⁻¹` for regular unbiased estimators.
/// The caller supplies the positive-definite expected information for the
/// entire sample. Matrix inversion retains its nonsingularity conditions.
pub fn cramer_rao_bound(
    information: &SymbolicExprMatrix,
) -> Result<SymbolicExprMatrix, InferenceError> {
    if information.rows() == 0 {
        return Err(InferenceError::InvalidDimension("empty information matrix"));
    }
    Ok(information.inverse()?)
}

/// Classifies real solutions to the score equations, preserving solver domain
/// guards and conditional, unsupported, or resource-limited outcomes.
/// These are stationary points, not necessarily maxima; constraints and
/// boundary optima are not searched.
pub fn solve_score_equations(
    log_likelihood: &Expr,
    parameters: &[Symbol],
    assumptions: &Assumptions,
) -> Result<SolveSet, InferenceError> {
    let score = score(log_likelihood, parameters)?;
    let equations = (0..score.rows())
        .map(|i| {
            let residual = score
                .entry(i, 0)?
                .with_conditions(score.domain_conditions().iter().cloned());
            Ok(Equation::equal(residual, zero()))
        })
        .collect::<Result<Vec<_>, InferenceError>>()?;
    Ok(solve_equation_set_with_assumptions(
        &equations,
        parameters,
        assumptions,
    )?)
}

/// The likelihood-ratio statistic `2(ℓ_full − ℓ_null)` from maximized log
/// likelihoods supplied by the caller for nested models on the same data.
pub fn likelihood_ratio_statistic(full: &Expr, null: &Expr) -> Result<Expr, InferenceError> {
    validate_model(full)?;
    validate_model(null)?;
    Ok(nonnegative(
        mul([int(2), sub(full.clone(), null.clone())]),
        "full log likelihood must be at least the null log likelihood",
    )?)
}

/// The Wald statistic `dᵀ V⁻¹ d`. Supply the estimated restriction vector
/// minus its null value, and its nonsingular positive-definite covariance `V`.
pub fn wald_statistic(
    difference: &[Expr],
    covariance: &SymbolicExprMatrix,
) -> Result<Expr, InferenceError> {
    inverse_quadratic_form(difference, covariance)
}

/// The score statistic `Uᵀ I⁻¹ U`, evaluated at the null fit. For nuisance
/// parameters supply the efficient score and efficient information, or the
/// full score and information at a restricted fit with nuisance score zero.
pub fn score_statistic(
    null_score: &[Expr],
    null_information: &SymbolicExprMatrix,
) -> Result<Expr, InferenceError> {
    inverse_quadratic_form(null_score, null_information)
}

fn inverse_quadratic_form(
    values: &[Expr],
    matrix: &SymbolicExprMatrix,
) -> Result<Expr, InferenceError> {
    let n = values.len();
    if n == 0 || matrix.shape() != (n, n) {
        return Err(InferenceError::InvalidDimension(
            "quadratic form requires a nonempty vector and a matching square matrix",
        ));
    }
    let column = column_matrix(
        values
            .iter()
            .cloned()
            .map(real)
            .collect::<Result<Vec<_>, _>>()?,
    )?;
    let statistic = column.transpose()?.mul(&matrix.solve(&column)?)?;
    let value = statistic
        .entry(0, 0)?
        .with_conditions(statistic.domain_conditions().iter().cloned());
    Ok(nonnegative(value, "test statistic must be nonnegative")?)
}

fn require_parameters(parameters: &[Symbol]) -> Result<(), InferenceError> {
    if parameters.is_empty() {
        return Err(InferenceError::InvalidDimension("empty parameter list"));
    }
    Ok(())
}

fn require_sample(size: usize) -> Result<(), InferenceError> {
    if size == 0 {
        return Err(InferenceError::EmptySample);
    }
    Ok(())
}

fn real_sample(sample: &[Expr]) -> Result<Vec<Expr>, InferenceError> {
    require_sample(sample.len())?;
    Ok(sample.iter().cloned().map(real).collect::<Result<_, _>>()?)
}

fn design_matrix(
    design: &[Vec<Expr>],
    sample_size: usize,
) -> Result<SymbolicExprMatrix, InferenceError> {
    require_sample(sample_size)?;
    if design.len() != sample_size || design[0].is_empty() {
        return Err(InferenceError::InvalidDimension(
            "design needs one row per observation and at least one column",
        ));
    }
    let rows = design
        .iter()
        .map(|row| row.iter().cloned().map(real).collect())
        .collect::<Result<_, _>>()?;
    Ok(SymbolicExprMatrix::from_rows(rows)?)
}

fn column_matrix(values: Vec<Expr>) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
    SymbolicExprMatrix::from_rows(values.into_iter().map(|value| vec![value]).collect())
}

fn validate_model(expression: &Expr) -> Result<(), InferenceError> {
    if is_exact_nonreal_gaussian(expression) {
        return Err(InferenceError::NonrealModel);
    }
    let assumptions = Assumptions::new();
    if let Some(condition) = expression.domain_conditions().iter().find(|condition| {
        assumptions.decide_domain_condition(condition) == PredicateDecision::False
    }) {
        return Err(InferenceError::DomainViolation(condition.clone()));
    }
    Ok(())
}

fn condition_mentions(condition: &DomainCondition, symbol: &Symbol) -> bool {
    let mentions = |value: &Expr| value.free_symbols_iter().any(|s| s == symbol);
    match condition {
        DomainCondition::NonZero(expression) => mentions(expression),
        DomainCondition::Predicate { args, .. } => args.iter().any(mentions),
    }
}

fn exact_count(value: &Expr, upper: Option<u64>) -> Result<u64, InferenceError> {
    value
        .as_rational()
        .filter(|value| value.is_integer())
        .and_then(ToPrimitive::to_u64)
        .filter(|&value| upper.is_none_or(|upper| value <= upper))
        .ok_or(InferenceError::InvalidObservation(
            "expected an exact nonnegative count within the support",
        ))
}

#[cfg(test)]
mod tests;
