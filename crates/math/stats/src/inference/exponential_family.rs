//! Canonical exponential-family representations of iid likelihoods.

use symrs::math::log_gamma;
use symrs::math::vector_calculus::{hessian, jacobian};
use symrs::{ExprExt, SymbolicExprMatrix};
use symrs_core::{Expr, Symbol};

use super::{InferenceError, exact_count, real_sample, validate_model};
use crate::expressions::{
    add, bounded_count, complement, div, exp, factorial, int, log, mul, neg, nonnegative, one, pi,
    positive, pow, rat, sub, zero,
};
use crate::{Distribution, Law, ProbabilityError};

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
