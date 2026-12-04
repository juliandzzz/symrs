//! Exact maximum likelihood estimates in closed model families.

use symrs::SymbolicExprMatrix;
use symrs_core::Expr;

use super::{InferenceError, column_matrix, design_matrix, real_sample, require_sample};
use crate::Distribution;
use crate::expressions::{add, div, int, is_zero, mul, nonnegative, positive, pow, sub};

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
        .collect::<Result<Vec<_>, symrs::SymbolicMatrixError>>()?;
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
