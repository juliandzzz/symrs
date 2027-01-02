//! Exact likelihood, estimation, and inference for symbolic statistical models.

pub mod glm;

use num_traits::ToPrimitive;
use symrs::math::vector_calculus::{VectorCalculusError, hessian, jacobian};
use symrs::math::{
    PredicateDecision, SolveSetError, SolveSetOptions, SymbolicMatrixError,
    is_exact_nonreal_gaussian, log_gamma,
};
use symrs::{
    Assumptions, Equation, ExprExt, Piecewise, SolveSet, SymbolicExprMatrix,
    solve_equation_set_with,
};
use symrs_core::{DomainCondition, Expr, ExprError, Symbol};
use thiserror::Error;

use crate::expressions::{
    add, binomial, binomial_tail, bounded_count, complement, div, exp, factorial, int, is_zero,
    log, mul, neg, nonnegative, one, pi, positive, pow, rat, real, sub, zero,
};
use crate::{Distribution, Law, ProbabilityError, piecewise};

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
    Ok(solve_equation_set_with(
        &equations,
        parameters,
        SolveSetOptions::new().with_assumptions(assumptions),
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

/// The factorization `log h(data) + η·T(data) − n A(η)` of an iid log likelihood.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SufficientFactorization {
    statistics: Vec<Expr>,
    log_carrier: Expr,
    natural_parameters: Vec<Expr>,
    coordinates: Vec<Symbol>,
    log_partition: Expr,
    sample_size: usize,
}

impl SufficientFactorization {
    /// Sample totals `T`, in natural-coordinate order.
    #[must_use]
    pub fn statistics(&self) -> &[Expr] {
        &self.statistics
    }

    /// Log of the parameter-independent carrier `h`.
    #[must_use]
    pub fn log_carrier(&self) -> &Expr {
        &self.log_carrier
    }

    /// Natural parameters of the supplied law in the selected coordinate order.
    #[must_use]
    pub fn natural_parameters(&self) -> &[Expr] {
        &self.natural_parameters
    }

    /// Per-observation log partition `A` over the supplied natural-coordinate symbols.
    #[must_use]
    pub fn log_partition(&self) -> &Expr {
        &self.log_partition
    }

    /// Mean vector and covariance matrix of the per-observation sufficient
    /// statistic, as the gradient column and Hessian of `A`.
    pub fn log_partition_derivatives(
        &self,
    ) -> Result<(SymbolicExprMatrix, SymbolicExprMatrix), InferenceError> {
        let gradient =
            jacobian(std::slice::from_ref(&self.log_partition), &self.coordinates)?.transpose()?;
        Ok((gradient, hessian(&self.log_partition, &self.coordinates)?))
    }

    /// Evaluates the factorization at the natural parameters of the supplied law.
    pub fn log_likelihood(&self) -> Result<Expr, InferenceError> {
        let partition = self
            .log_partition
            .subs(self.coordinates.iter().zip(&self.natural_parameters))?;
        let statistic = add(self
            .statistics
            .iter()
            .zip(&self.natural_parameters)
            .map(|(t, eta)| mul([t.clone(), eta.clone()])));
        let result = add([
            self.log_carrier.clone(),
            statistic,
            mul([neg(int(self.sample_size)), partition]),
        ]);
        validate_model(&result)?;
        Ok(result)
    }
}

/// Returns the canonical factorization for Normal (`x, x²`), Poisson (`x`),
/// Bernoulli (`x`), Exponential (`x`), or shape–rate Gamma (`log x, x`).
/// Natural coordinates are real symbols for differentiating `A`; their
/// order is that of the corresponding statistics. Discrete observations
/// must be exact counts, and degenerate discrete parameter values do not
/// have finite log partition coordinates.
pub fn sufficient_factorization(
    law: &Distribution,
    sample: &[Expr],
    coordinates: &[Symbol],
) -> Result<SufficientFactorization, InferenceError> {
    let dimension = match &law.0 {
        Law::Normal(..) | Law::Gamma(..) => 2,
        Law::Poisson(_) | Law::Bernoulli(_) | Law::Exponential(_) => 1,
        _ => {
            return Err(ProbabilityError::Unsupported("canonical sufficient factorization").into());
        }
    };
    if coordinates.len() != dimension || (dimension == 2 && coordinates[0] == coordinates[1]) {
        return Err(InferenceError::InvalidDimension(
            "one distinct coordinate symbol is required per sufficient statistic",
        ));
    }
    let sample = real_sample(sample)?;
    let t = Expr::from(&coordinates[0]);
    let (statistics, log_carrier, natural_parameters, log_partition) = match &law.0 {
        Law::Normal(mean, variance) => {
            let s = positive(
                neg(Expr::from(&coordinates[1])),
                "negative quadratic natural coordinate",
            )?;
            let partition = add([
                div(pow(t, 2), mul([int(4), s.clone()])),
                mul([rat(1, 2), sub(log(pi()), log(s))]),
            ]);
            (
                vec![
                    add(sample.iter().cloned()),
                    add(sample.iter().cloned().map(|x| pow(x, 2))),
                ],
                zero(),
                vec![
                    div(mean.clone(), variance.clone()),
                    div(rat(-1, 2), variance.clone()),
                ],
                partition,
            )
        }
        Law::Poisson(rate) => {
            let eta = log(positive(rate.clone(), "positive Poisson rate")?);
            let log_factorials = sample
                .iter()
                .map(|value| {
                    let count = exact_count(value, None)?;
                    bounded_count(count)?;
                    Ok(log(int(factorial(count))))
                })
                .collect::<Result<Vec<_>, InferenceError>>()?;
            (
                vec![add(sample.iter().cloned())],
                neg(add(log_factorials)),
                vec![eta],
                exp(t),
            )
        }
        Law::Bernoulli(p) => {
            let odds = div(
                positive(p.clone(), "positive Bernoulli success probability")?,
                positive(
                    complement(p.clone()),
                    "positive Bernoulli failure probability",
                )?,
            );
            for observation in &sample {
                exact_count(observation, Some(1))?;
            }
            (
                vec![add(sample.iter().cloned())],
                zero(),
                vec![log(odds)],
                log(add([one(), exp(t)])),
            )
        }
        Law::Exponential(rate) => {
            let observations = sample
                .iter()
                .cloned()
                .map(|x| nonnegative(x, "Exponential observation"))
                .collect::<Result<Vec<_>, _>>()?;
            (
                vec![add(observations)],
                zero(),
                vec![neg(rate.clone())],
                neg(log(neg(t))),
            )
        }
        Law::Gamma(shape, rate) => {
            let observations = sample
                .iter()
                .cloned()
                .map(|x| positive(x, "Gamma observation"))
                .collect::<Result<Vec<_>, _>>()?;
            let a = positive(add([t, one()]), "Gamma shape in natural coordinates")?;
            let s = neg(Expr::from(&coordinates[1]));
            let partition = sub(log_gamma(a.clone()), mul([a, log(s)]));
            (
                vec![
                    add(observations.iter().cloned().map(log)),
                    add(observations),
                ],
                zero(),
                vec![sub(shape.clone(), one()), neg(rate.clone())],
                partition,
            )
        }
        _ => unreachable!("supported exponential families were checked before the construction"),
    };
    Ok(SufficientFactorization {
        statistics,
        log_carrier,
        natural_parameters,
        coordinates: coordinates.to_vec(),
        log_partition,
        sample_size: sample.len(),
    })
}

/// Maximum-likelihood fit for real Gaussian errors of common unknown variance.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LinearRegressionFit {
    coefficients: SymbolicExprMatrix,
    variance: Expr,
}

impl LinearRegressionFit {
    /// Fitted coefficient column in design-column order.
    #[must_use]
    pub fn coefficients(&self) -> &SymbolicExprMatrix {
        &self.coefficients
    }

    /// Maximum-likelihood error variance (divisor `n`, not residual degrees of freedom).
    #[must_use]
    pub fn variance(&self) -> &Expr {
        &self.variance
    }
}

/// Fits an iid Normal law with unknown mean and positive variance.
/// A constant sample has no finite maximizer in this model.
pub fn normal_mle(sample: &[Expr]) -> Result<Distribution, InferenceError> {
    let sample = real_sample(sample)?;
    let n = sample.len();
    let mean = div(add(sample.iter().cloned()), int(n));
    let variance = div(
        sum_squares(sample.into_iter().map(|x| sub(x, mean.clone()))),
        int(n),
    );
    let variance = require_nonzero(variance, "all observations are identical")?;
    Ok(Distribution::normal(mean, variance)?)
}

/// Fits an iid Poisson law to exact counts, including the zero-rate boundary.
pub fn poisson_mle(sample: &[u64]) -> Result<Distribution, InferenceError> {
    require_sample(sample.len())?;
    let mean = div(add(sample.iter().copied().map(int)), int(sample.len()));
    Ok(Distribution::poisson(mean)?)
}

/// Fits an iid Bernoulli law, including the point masses at zero and one.
pub fn bernoulli_mle(sample: &[bool]) -> Result<Distribution, InferenceError> {
    require_sample(sample.len())?;
    let successes = sample.iter().filter(|&&success| success).count();
    Ok(Distribution::bernoulli(div(
        int(successes),
        int(sample.len()),
    ))?)
}

/// Fits the rate of an iid Exponential law to nonnegative real observations.
/// An all-zero sample has no finite maximizer.
pub fn exponential_mle(sample: &[Expr]) -> Result<Distribution, InferenceError> {
    require_sample(sample.len())?;
    let observations = sample
        .iter()
        .cloned()
        .map(|value| nonnegative(value, "Exponential observation"))
        .collect::<Result<Vec<_>, _>>()?;
    let sum = require_nonzero(add(observations), "all observations are zero")?;
    let sum = positive(sum, "total Exponential sample time")?;
    Ok(Distribution::exponential(div(int(sample.len()), sum))?)
}

/// Fits the rate of an iid Gamma law with known positive shape and strictly
/// positive real observations, using the shape–rate convention.
pub fn gamma_rate_mle(shape: &Expr, sample: &[Expr]) -> Result<Distribution, InferenceError> {
    require_sample(sample.len())?;
    let shape = positive(shape.clone(), "Gamma shape")?;
    let observations = sample
        .iter()
        .cloned()
        .map(|value| positive(value, "Gamma observation"))
        .collect::<Result<Vec<_>, _>>()?;
    let sum = positive(add(observations), "total Gamma sample time")?;
    let rate = div(mul([int(sample.len()), shape.clone()]), sum);
    Ok(Distribution::gamma(shape, rate)?)
}

/// Fits iid Gaussian errors with mean `Xβ` and common unknown variance.
/// Include a column of ones for an intercept. The fit requires full column
/// rank and positive residual sum of squares; symbolic conditions are retained.
pub fn linear_regression_mle(
    design: &[Vec<Expr>],
    response: &[Expr],
) -> Result<LinearRegressionFit, InferenceError> {
    let x = design_matrix(design, response.len())?;
    let y = column_matrix(real_sample(response)?)?;
    if x.rows() < x.columns() {
        return Err(InferenceError::InvalidDimension(
            "full column rank requires at least as many observations as coefficients",
        ));
    }
    let xt = x.transpose()?;
    let coefficients = xt.mul(&x)?.solve(&xt.mul(&y)?)?;
    if x.rows() == x.columns() {
        return Err(InferenceError::NoFiniteMaximum(
            "a square full-rank design fits every observation exactly",
        ));
    }
    let prediction = x.mul(&coefficients)?;
    let residuals = (0..x.rows())
        .map(|i| Ok(sub(y.entry(i, 0)?, prediction.entry(i, 0)?)))
        .collect::<Result<Vec<_>, symrs::math::SymbolicMatrixError>>()?;
    let sum =
        sum_squares(residuals).with_conditions(prediction.domain_conditions().iter().cloned());
    let sum = require_nonzero(sum, "the design fits every observation exactly")?;
    let variance = positive(div(sum, int(response.len())), "error variance")?;
    Ok(LinearRegressionFit {
        coefficients,
        variance,
    })
}

fn sum_squares(values: impl IntoIterator<Item = Expr>) -> Expr {
    add(values.into_iter().map(|value| pow(value, 2)))
}

fn require_nonzero(value: Expr, reason: &'static str) -> Result<Expr, InferenceError> {
    if is_zero(&value) {
        return Err(InferenceError::NoFiniteMaximum(reason));
    }
    Ok(value)
}

/// CDF of the `rank`-th smallest of `sample_size` iid draws. Works for
/// continuous and discrete laws; ties count toward the event `X ≤ x`.
pub fn order_statistic_cdf(
    law: &Distribution,
    sample_size: u64,
    rank: u64,
    x: &Expr,
) -> Result<Piecewise, InferenceError> {
    require_order(sample_size, rank)?;
    let cdf = law.cdf(x)?;
    let tail = |value: &Expr| binomial_tail(sample_size, rank, value);
    let branches = cdf
        .branches()
        .iter()
        .map(|branch| (tail(&branch.value), branch.condition.clone()));
    Ok(piecewise(branches, tail(default_value(&cdf))))
}

/// Mass at an integer of the `rank`-th smallest of `sample_size` iid draws
/// from a discrete law, including ties.
pub fn order_statistic_pmf(
    law: &Distribution,
    sample_size: u64,
    rank: u64,
    k: i64,
) -> Result<Expr, InferenceError> {
    require_order(sample_size, rank)?;
    if sample_size == 1 {
        return Ok(law.pmf(k)?);
    }
    if !law.0.is_discrete() {
        return Err(ProbabilityError::Undefined("PMF of a continuous law; use PDF").into());
    }
    let k = int(k);
    let at = law.cdf(&k)?;
    let before = law.cdf(&sub(k, one()))?;
    Ok(sub(
        binomial_tail(sample_size, rank, default_value(&at)),
        binomial_tail(sample_size, rank, default_value(&before)),
    ))
}

/// PDF of the `rank`-th smallest iid draw from a continuous law. It uses
/// the same endpoint convention and support branches as the base PDF.
pub fn order_statistic_pdf(
    law: &Distribution,
    sample_size: u64,
    rank: u64,
    x: &Expr,
) -> Result<Piecewise, InferenceError> {
    require_order(sample_size, rank)?;
    let pdf = law.pdf(x)?;
    let density = default_value(&pdf);
    if is_zero(density) || sample_size == 1 {
        return Ok(pdf);
    }
    // On the PDF support, the CDF default gives the interior expression,
    // with its continuous extension at included endpoints.
    let cdf = law.cdf(x)?;
    let cdf = default_value(&cdf);
    let default = mul([
        int(binomial(sample_size, rank) * rank),
        pow(cdf.clone(), rank - 1),
        pow(complement(cdf.clone()), sample_size - rank),
        density.clone(),
    ]);
    let branches = pdf
        .branches()
        .iter()
        .map(|branch| (branch.value.clone(), branch.condition.clone()));
    Ok(piecewise(branches, default))
}

fn require_order(sample_size: u64, rank: u64) -> Result<(), InferenceError> {
    if rank == 0 || rank > sample_size {
        return Err(InferenceError::InvalidOrder { rank, sample_size });
    }
    Ok(bounded_count(sample_size)?)
}

fn default_value(piecewise: &Piecewise) -> &Expr {
    piecewise
        .default()
        .expect("distribution PDFs and CDFs always have a default branch")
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
mod tests {
    use std::collections::BTreeMap;
    use std::num::NonZeroU64;

    use num_traits::ToPrimitive;
    use symrs::Predicate;
    use symrs::math::{BinaryPrecision, evaluate_real, log_gamma};

    use super::glm::GlmFamily;
    use super::*;
    use crate::Distribution;
    use crate::expressions::{div, i, log, one, pi, positive, pow, rat};

    #[test]
    fn normal_score_and_observed_information_use_the_supplied_data() {
        let x = Symbol::new("x");
        let parameters = [Symbol::new("m"), Symbol::new("v")];
        let density = normal_log_density(&x, &parameters);
        let likelihood = log_likelihood(&density, &x, &[one(), int(3)]).unwrap();
        let gradient = score(&likelihood, &parameters).unwrap();
        let information = observed_fisher_information(&likelihood, &parameters).unwrap();
        let at = |matrix: &SymbolicExprMatrix, row, column| {
            matrix
                .entry(row, column)
                .unwrap()
                .subs([(&parameters[0], int(2)), (&parameters[1], int(3))])
                .unwrap()
        };

        assert_rational(&at(&gradient, 0, 0), 0, 1);
        assert_rational(&at(&gradient, 1, 0), -2, 9);
        assert_rational(&at(&information, 0, 0), 2, 3);
        assert_rational(&at(&information, 0, 1), 0, 1);
        assert_rational(&at(&information, 1, 0), 0, 1);
        assert_rational(&at(&information, 1, 1), -1, 27);
    }

    #[test]
    fn expected_information_uses_model_moments_and_scales_cramer_rao_bound() {
        let x = Symbol::new("x");
        let parameters = [Symbol::new("m"), Symbol::new("v")];
        let density = normal_log_density(&x, &parameters);
        let law =
            Distribution::normal(Expr::from(&parameters[0]), Expr::from(&parameters[1])).unwrap();
        let mean = law.mean().unwrap();
        let variance = law.variance().unwrap();
        let expected = expected_fisher_information(&density, &x, &parameters, 3, |value| {
            // Normal observed information is at most quadratic in x. Its exact
            // expectation uses the centered Taylor terms of orders 0 and 2.
            let at_mean = |expr: &Expr| expr.subs([(&x, &mean)]);
            let second = value.diff(&x).unwrap().diff(&x).unwrap();
            Ok(add([
                at_mean(value)?,
                mul([rat(1, 2), variance.clone(), at_mean(&second)?]),
            ]))
        })
        .unwrap();
        let single = law.fisher_information().unwrap();
        let at = |expr: Expr| {
            expr.subs([(&parameters[0], int(2)), (&parameters[1], int(3))])
                .unwrap()
        };
        let bound = cramer_rao_bound(&expected).unwrap();
        let identity = expected.mul(&bound).unwrap();
        for row in 0..2 {
            for column in 0..2 {
                assert_eq!(
                    at(expected.entry(row, column).unwrap()).as_rational(),
                    at(mul([int(3), single.entry(row, column).unwrap()])).as_rational(),
                );
                assert_rational(
                    &at(identity.entry(row, column).unwrap()),
                    i64::from(row == column),
                    1,
                );
            }
        }
        assert!(!expected.domain_conditions().is_empty());
        assert_rational(&at(bound.entry(0, 0).unwrap()), 1, 1);
        assert_rational(&at(bound.entry(1, 1).unwrap()), 6, 1);
        assert_rational(&at(bound.entry(0, 1).unwrap()), 0, 1);
        assert!(matches!(
            expected_fisher_information(&density, &x, &parameters, 1, |entry| Ok(entry.clone())),
            Err(InferenceError::UnboundObservation(_))
        ));
    }

    #[test]
    fn generic_score_solving_keeps_domain_validity_without_certifying_maxima() {
        let theta = Symbol::new("theta");
        let t = Expr::from(&theta);
        let parameters = std::slice::from_ref(&theta);
        let square = pow(t.clone(), 2);
        let SolveSet::Finite { roots, .. } =
            solve_score_equations(&square, parameters, &Assumptions::new()).unwrap()
        else {
            panic!("expected a stationary point at the minimum");
        };
        assert_eq!(roots.len(), 1);
        assert!(roots[0].coordinates()[0].is_zero());

        let restricted = square.with_domain_condition(DomainCondition::NonZero(t.clone()));
        assert!(matches!(
            solve_score_equations(&restricted, parameters, &Assumptions::new()).unwrap(),
            SolveSet::Empty
        ));
        assert!(matches!(
            solve_score_equations(&Expr::apply("sin", [t]), parameters, &Assumptions::new())
                .unwrap(),
            SolveSet::Unsupported(_)
        ));
    }

    #[test]
    fn invalid_sample_or_domain_is_rejected_before_derivatives() {
        let x = Symbol::new("x");
        let positive_log = log(Expr::from(&x));
        assert_eq!(
            log_likelihood(&positive_log, &x, &[]),
            Err(InferenceError::EmptySample)
        );
        assert!(log_likelihood(&positive_log, &x, &[i()]).is_err());
        assert!(matches!(
            log_likelihood(&positive_log, &x, &[zero()]),
            Err(InferenceError::DomainViolation(_))
        ));
        assert!(score(&one(), &[]).is_err());
        assert!(score(&one(), &[x.clone(), x.clone()]).is_err());
        assert_eq!(
            expected_fisher_information(&positive_log, &x, std::slice::from_ref(&x), 1, |expr| Ok(
                expr.clone()
            )),
            Err(InferenceError::ObservationIsParameter)
        );
    }

    #[test]
    fn closed_family_mles_are_exact_and_handle_boundaries() {
        let normal = normal_mle(&[one(), int(3)]).unwrap();
        assert_eq!(normal, Distribution::normal(int(2), one()).unwrap());
        assert_eq!(
            poisson_mle(&[0, 2, 1]).unwrap(),
            Distribution::poisson(one()).unwrap()
        );
        assert_eq!(
            poisson_mle(&[0, 0]).unwrap(),
            Distribution::poisson(zero()).unwrap()
        );
        assert_eq!(
            exponential_mle(&[zero(), int(2)]).unwrap(),
            Distribution::exponential(one()).unwrap()
        );
        assert_eq!(
            bernoulli_mle(&[true, true, false]).unwrap(),
            Distribution::bernoulli(rat(2, 3)).unwrap()
        );
        assert_eq!(
            bernoulli_mle(&[true]).unwrap(),
            Distribution::bernoulli(one()).unwrap()
        );
        assert_eq!(
            gamma_rate_mle(&int(2), &[one(), int(3)]).unwrap(),
            Distribution::gamma(int(2), one()).unwrap()
        );

        assert!(matches!(
            normal_mle(&[one(), one()]),
            Err(InferenceError::NoFiniteMaximum(_))
        ));
        assert!(matches!(
            exponential_mle(&[zero()]),
            Err(InferenceError::NoFiniteMaximum(_))
        ));
        assert!(gamma_rate_mle(&one(), &[zero()]).is_err());
        assert!(exponential_mle(&[int(-1)]).is_err());
        assert_eq!(poisson_mle(&[]), Err(InferenceError::EmptySample));
    }

    #[test]
    fn linear_regression_mle_uses_rss_over_n_and_requires_rank_and_positive_variance() {
        let design = [vec![one(), zero()], vec![one(), one()], vec![one(), int(2)]];
        let fit = linear_regression_mle(&design, &[one(), int(4), int(3)]).unwrap();
        assert_rational(&fit.coefficients().entry(0, 0).unwrap(), 5, 3);
        assert_rational(&fit.coefficients().entry(1, 0).unwrap(), 1, 1);
        assert_rational(fit.variance(), 8, 9);
        assert!(matches!(
            linear_regression_mle(&design, &[one(), int(2), int(3)]),
            Err(InferenceError::NoFiniteMaximum(_))
        ));
        let rank_deficient = [vec![one(), one()], vec![one(), one()], vec![one(), one()]];
        assert!(matches!(
            linear_regression_mle(&rank_deficient, &[one(), int(4), int(3)]),
            Err(InferenceError::Matrix(SymbolicMatrixError::Underdetermined))
        ));
    }

    #[test]
    fn natural_normal_partition_derivatives_are_sufficient_moments() {
        let eta = [Symbol::new("eta1"), Symbol::new("eta2")];
        let law = Distribution::normal(int(2), one()).unwrap();
        let factor = sufficient_factorization(&law, &[one(), int(3)], &eta).unwrap();
        assert_eq!(factor.statistics(), &[int(4), int(10)]);
        let expected = add([int(-1), log(rat(1, 2)), neg(log(pi()))]);
        assert_formula(factor.log_likelihood().unwrap().expand().unwrap(), expected);
        assert_eq!(factor.natural_parameters(), &[int(2), rat(-1, 2)]);
        let (mean, covariance) = factor.log_partition_derivatives().unwrap();
        let at = |matrix: &SymbolicExprMatrix, row, column| {
            matrix
                .entry(row, column)
                .unwrap()
                .subs(eta.iter().zip(factor.natural_parameters()))
                .unwrap()
        };
        assert_rational(&at(&mean, 0, 0), 2, 1);
        assert_rational(&at(&mean, 1, 0), 5, 1);
        assert_rational(&at(&covariance, 0, 0), 1, 1);
        assert_rational(&at(&covariance, 0, 1), 4, 1);
        assert_rational(&at(&covariance, 1, 1), 18, 1);
    }

    #[test]
    fn factorization_matches_gamma_exponential_and_discrete_log_likelihoods() {
        let eta = [Symbol::new("eta1"), Symbol::new("eta2")];
        let sample = [one(), int(2)];
        let exp = Distribution::exponential(int(2)).unwrap();
        let poisson = Distribution::poisson(int(2)).unwrap();
        let gamma = Distribution::gamma(int(2), int(3)).unwrap();
        let bernoulli = Distribution::bernoulli(rat(1, 4)).unwrap();
        for (law, expected) in [
            (&exp, 2.0 * 2.0_f64.ln() - 6.0),
            (&poisson, 2.0 * 2.0_f64.ln() - 4.0),
        ] {
            let factor = sufficient_factorization(law, &sample, &eta[..1]).unwrap();
            assert_numeric(&factor.log_likelihood().unwrap(), expected);
        }
        let factor = sufficient_factorization(&bernoulli, &[zero(), one()], &eta[..1]).unwrap();
        let bernoulli_likelihood = add([log(rat(1, 3)), mul([int(-2), log(rat(4, 3))])]);
        assert_formula(
            factor.log_likelihood().unwrap().simplify().unwrap(),
            bernoulli_likelihood,
        );
        let factor = sufficient_factorization(&gamma, &sample, &eta).unwrap();
        let gamma_likelihood = add([
            int(-9),
            log(int(2)),
            mul([int(4), log(int(3))]),
            mul([int(-2), log_gamma(int(2))]),
        ]);
        assert_formula(
            factor.log_likelihood().unwrap().expand().unwrap(),
            gamma_likelihood,
        );
        let (_, covariance) = factor.log_partition_derivatives().unwrap();
        let cross = covariance
            .entry(0, 1)
            .unwrap()
            .subs(eta.iter().zip(factor.natural_parameters()))
            .unwrap();
        assert_rational(&cross, 1, 3);
        assert!(sufficient_factorization(&poisson, &[rat(1, 2)], &eta[..1]).is_err());
        assert!(
            sufficient_factorization(
                &Distribution::bernoulli(zero()).unwrap(),
                &[zero()],
                &eta[..1]
            )
            .is_err()
        );
    }

    #[test]
    fn canonical_glm_deviance_handles_saturated_counts_and_continuous_families() {
        let binomial = GlmFamily::Binomial(NonZeroU64::new(4).unwrap());
        assert_rational(
            &GlmFamily::Gaussian
                .deviance(&[one(), int(3)], &[zero(), int(5)])
                .unwrap(),
            5,
            1,
        );
        assert_rational(
            &GlmFamily::Poisson.deviance(&[zero()], &[int(3)]).unwrap(),
            6,
            1,
        );
        assert_numeric(
            &binomial
                .deviance(&[zero(), int(4)], &[one(), int(2)])
                .unwrap(),
            8.0 * ((4.0_f64 / 3.0).ln() + 2.0_f64.ln()),
        );
        assert_numeric(
            &GlmFamily::Gamma.deviance(&[int(2)], &[one()]).unwrap(),
            2.0 * (1.0 - 2.0_f64.ln()),
        );
        assert_rational(&GlmFamily::Gamma.canonical_link(&int(2)).unwrap(), -1, 2);
        assert_rational(&GlmFamily::Gamma.inverse_link(&rat(-1, 2)).unwrap(), 2, 1);
        assert_rational(&binomial.inverse_link(&zero()).unwrap(), 2, 1);
        assert!(GlmFamily::Gamma.inverse_link(&one()).is_err());
        assert!(GlmFamily::Poisson.deviance(&[rat(3, 2)], &[one()]).is_err());
        assert!(binomial.deviance(&[int(5)], &[one()]).is_err());
        assert!(binomial.deviance(&[int(4)], &[int(4)]).is_err());
    }

    #[test]
    fn canonical_glm_weights_and_fisher_scoring_step_agree() {
        let mu = Expr::symbol("mu");
        let design = [vec![one()], vec![one()]];
        let fit = GlmFamily::Poisson
            .fisher_scoring(&design, &[int(3), zero()], &[mu.clone(), int(3)], &one())
            .unwrap();
        let at = |expr: &Expr| expr.subs([(&mu, int(2))]).unwrap();
        assert_rational(&at(&fit.weights()[0]), 2, 1);
        assert_rational(&at(&fit.score().entry(0, 0).unwrap()), -2, 1);
        assert_rational(&at(&fit.information().entry(0, 0).unwrap()), 5, 1);
        assert_rational(
            &at(&fit.coefficient_step().unwrap().entry(0, 0).unwrap()),
            -2,
            5,
        );
        assert_numeric(&at(&fit.working_response()[0]), 2.0_f64.ln() + 0.5);

        let binomial = GlmFamily::Binomial(NonZeroU64::new(4).unwrap());
        for (family, dispersion, expected) in [
            (GlmFamily::Gaussian, int(3), rat(1, 3)),
            (GlmFamily::Gamma, int(3), rat(4, 3)),
            (binomial, one(), one()),
        ] {
            let fit = family
                .fisher_scoring(&[vec![one()]], &[int(2)], &[int(2)], &dispersion)
                .unwrap();
            assert_eq!(fit.weights(), std::slice::from_ref(&expected));
            assert_eq!(fit.information().entry(0, 0).unwrap(), expected);
            assert_rational(&fit.score().entry(0, 0).unwrap(), 0, 1);
        }
    }

    #[test]
    fn likelihood_ratio_wald_and_score_statistics_use_correct_scaling() {
        assert_rational(
            &likelihood_ratio_statistic(&int(-4), &int(-7)).unwrap(),
            6,
            1,
        );
        assert!(likelihood_ratio_statistic(&int(-7), &int(-4)).is_err());
        let matrix =
            SymbolicExprMatrix::from_rows(vec![vec![int(2), one()], vec![one(), int(2)]]).unwrap();
        assert_rational(&wald_statistic(&[one(), int(2)], &matrix).unwrap(), 2, 1);
        assert_rational(&score_statistic(&[one(), int(2)], &matrix).unwrap(), 2, 1);
        assert!(score_statistic(&[one()], &matrix).is_err());
    }

    #[test]
    fn uniform_order_statistic_preserves_support_and_exact_cdf_pdf() {
        let law = Distribution::uniform(zero(), one()).unwrap();
        let quarter = rat(1, 4);
        let cdf = order_statistic_cdf(&law, 3, 2, &quarter).unwrap();
        let pdf = order_statistic_pdf(&law, 3, 2, &quarter).unwrap();
        assert_rational(cdf.default().unwrap(), 5, 32);
        assert_rational(pdf.default().unwrap(), 9, 8);
        assert_rational(
            order_statistic_cdf(&law, 3, 2, &int(2))
                .unwrap()
                .default()
                .unwrap(),
            1,
            1,
        );
        assert_rational(
            order_statistic_pdf(&law, 3, 1, &zero())
                .unwrap()
                .default()
                .unwrap(),
            3,
            1,
        );
        assert_rational(
            order_statistic_pdf(&law, 3, 1, &int(-1))
                .unwrap()
                .default()
                .unwrap(),
            0,
            1,
        );
        let x = Expr::symbol("x");
        let symbolic = order_statistic_pdf(&law, 3, 2, &x).unwrap();
        assert_eq!(symbolic.branches().len(), 2);
        assert_eq!(symbolic.branches()[0].condition, Predicate::negative(x));
    }

    #[test]
    fn discrete_order_statistic_cdf_is_right_continuous_and_pdf_is_refused() {
        let law = Distribution::bernoulli(rat(1, 4)).unwrap();
        assert_rational(
            order_statistic_cdf(&law, 2, 2, &zero())
                .unwrap()
                .default()
                .unwrap(),
            9,
            16,
        );
        assert_rational(
            order_statistic_cdf(&law, 2, 1, &rat(1, 2))
                .unwrap()
                .default()
                .unwrap(),
            15,
            16,
        );
        assert_rational(
            order_statistic_cdf(&law, 2, 1, &one())
                .unwrap()
                .default()
                .unwrap(),
            1,
            1,
        );
        assert!(order_statistic_pdf(&law, 2, 1, &one()).is_err());
        assert!(matches!(
            order_statistic_cdf(&law, 2, 3, &one()),
            Err(InferenceError::InvalidOrder { .. })
        ));
    }

    #[test]
    fn discrete_order_statistic_pmf_accounts_for_ties_and_rejects_invalid_inputs() {
        let law = Distribution::bernoulli(rat(1, 2)).unwrap();
        assert_rational(&order_statistic_pmf(&law, 2, 2, 1).unwrap(), 3, 4);
        assert_rational(&order_statistic_pmf(&law, 2, 2, 0).unwrap(), 1, 4);
        assert_rational(&order_statistic_pmf(&law, 2, 1, 1).unwrap(), 1, 4);
        assert_rational(&order_statistic_pmf(&law, 2, 2, i64::MIN).unwrap(), 0, 1);
        let binomial = Distribution::binomial(2, rat(1, 2)).unwrap();
        assert_rational(&order_statistic_pmf(&binomial, 2, 2, 1).unwrap(), 1, 2);
        assert!(order_statistic_pmf(&law, 2, 0, 1).is_err());
        let continuous = Distribution::normal(zero(), one()).unwrap();
        assert!(order_statistic_pmf(&continuous, 2, 2, 1).is_err());
    }

    fn normal_log_density(observation: &Symbol, parameters: &[Symbol; 2]) -> Expr {
        let v = positive(Expr::from(&parameters[1]), "variance").unwrap();
        let dx = sub(Expr::from(observation), Expr::from(&parameters[0]));
        mul([rat(-1, 2), add([log(v.clone()), div(pow(dx, 2), v)])])
    }

    fn assert_formula(actual: Expr, expected: Expr) {
        assert_eq!(
            actual,
            expected.with_conditions(actual.domain_conditions().iter().cloned())
        );
    }

    fn assert_rational(value: &Expr, n: i64, d: i64) {
        assert_eq!(value.as_rational(), rat(n, d).as_rational(), "{value}");
    }

    fn assert_numeric(value: &Expr, expected: f64) {
        let actual = evaluate_real(value, &BTreeMap::new(), BinaryPrecision::new(53).unwrap())
            .unwrap_or_else(|error| panic!("{value}: {error}"))
            .to_rational()
            .to_f64()
            .unwrap();
        assert!(
            (actual - expected).abs() < 1e-12,
            "expected {expected}, got {actual}: {value}"
        );
    }
}
