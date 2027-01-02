//! Conditional Gaussian kernels and posterior-mean identities.

use symrs::math::REAL_POSITIVE_DOMAIN_PREDICATE;
use symrs::{DomainCondition, Expr, ln, pi};

use super::{GenerativeError, check_dimension};

/// Isotropic Gaussian transition with mean `α x₀` and covariance `v I`.
/// A zero-variance kernel represents a Dirac mass; it has no Lebesgue density or score.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GaussianKernel {
    signal: Expr,
    variance: Expr,
}

impl GaussianKernel {
    pub(super) fn new(signal: Expr, variance: Expr) -> Self {
        Self { signal, variance }
    }

    /// Returns `(α, v)`, the conditional mean multiplier and per-coordinate variance.
    pub fn coefficients(&self) -> (&Expr, &Expr) {
        (&self.signal, &self.variance)
    }

    /// Returns the squared signal coefficient per unit variance, `α²/v`.
    pub fn signal_to_noise(&self) -> Result<Expr, GenerativeError> {
        Ok(self
            .signal
            .pow_i64(2)?
            .div(&positive(&self.variance, "variance")?)?)
    }

    /// Exact conditional log-density, for `v > 0`.
    pub fn log_density(
        &self,
        observed: &[Expr],
        initial: &[Expr],
    ) -> Result<Expr, GenerativeError> {
        let variance = positive(&self.variance, "variance")?;
        let residual = self.residual(observed, initial)?;
        let squared = Expr::add(residual.iter().map(|r| r * r));
        Ok(
            -(ln(2 * pi() * &variance) * Expr::integer(observed.len()) + squared.div(&variance)?)
                * Expr::rational(1, 2)?,
        )
    }

    /// Score `∇ₓ log p(x | x₀) = (α x₀ − x)/v`, for `v > 0`.
    pub fn conditional_score(
        &self,
        observed: &[Expr],
        initial: &[Expr],
    ) -> Result<Vec<Expr>, GenerativeError> {
        let variance = positive(&self.variance, "variance")?;
        self.residual(observed, initial)?
            .into_iter()
            .map(|r| Ok((-r).div(&variance)?))
            .collect()
    }

    /// Tweedie posterior mean `E[X₀ | X=x] = (x + v ∇ log p(x))/α`.
    /// Requires real nonzero `α`, `v > 0`, and the marginal score of the same
    /// Gaussian channel, with enough integrability to differentiate under the integral.
    pub fn tweedie_mean(
        &self,
        observed: &[Expr],
        marginal_score: &[Expr],
    ) -> Result<Vec<Expr>, GenerativeError> {
        check_dimension(observed.len(), marginal_score.len())?;
        let variance = positive(&self.variance, "variance")?;
        observed
            .iter()
            .zip(marginal_score)
            .map(|(x, s)| Ok((x + &variance * s).div(&self.signal)?))
            .collect()
    }

    fn residual(&self, observed: &[Expr], initial: &[Expr]) -> Result<Vec<Expr>, GenerativeError> {
        check_dimension(observed.len(), initial.len())?;
        Ok(observed
            .iter()
            .zip(initial)
            .map(|(x, z)| x - &self.signal * z)
            .collect())
    }
}

pub(super) fn positive(value: &Expr, parameter: &'static str) -> Result<Expr, GenerativeError> {
    if let Some(q) = value.as_rational() {
        if q <= &num_rational::BigRational::ZERO {
            return Err(GenerativeError::NonPositive { parameter });
        }
        return Ok(value.clone());
    }
    Ok(value.with_domain_condition(DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [value.clone()],
    )))
}
