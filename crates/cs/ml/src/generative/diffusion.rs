//! Exact scalar-schedule diffusion, including clock-oriented time reversal.

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::{Expr, Symbol, SymbolicExprMatrix, exp, substitute};
use symrs_sde::{SdeConvention, SdeSystem};

use super::{GaussianKernel, GenerativeError, check_dimension};

/// The linear Itô realization `dX = f(t) X dt + g(t) dW` of a Gaussian path.
/// In particular, the rectified-flow realization shares the one-time marginals
/// of straight independent-noise interpolation, not its joint law across times.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiffusionPath {
    time: Symbol,
    schedule: Schedule,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum Schedule {
    Vp {
        beta_start: Expr,
        beta_delta: Expr,
    },
    Ve {
        sigma_min_squared: Expr,
        twice_rate: Expr,
    },
    Edm,
    Rectified,
}

impl DiffusionPath {
    /// Variance preservation with linear `β` between two positive endpoints.
    /// Defined on `[0, 1]`: `f = −β/2`, `g² = β`.
    pub fn vp(
        time: Symbol,
        beta_start: BigRational,
        beta_end: BigRational,
    ) -> Result<Self, GenerativeError> {
        let beta_start = positive_parameter(beta_start, "initial beta")?;
        let beta_end = positive_parameter(beta_end, "final beta")?;
        Ok(Self {
            time,
            schedule: Schedule::Vp {
                beta_delta: beta_end - &beta_start,
                beta_start,
            },
        })
    }

    /// VE with `σ(t) = σ_min exp(rate t)` on `t ≥ 0`, for positive parameters.
    /// A clean observation specified at `s` incurs variance `σ(t)² − σ(s)²`.
    /// The alternative `σ(t)²` convention initializes with independent
    /// `N(0, σ_min² I)` corruption at time zero.
    pub fn ve(
        time: Symbol,
        sigma_min: BigRational,
        rate: BigRational,
    ) -> Result<Self, GenerativeError> {
        let sigma_min = positive_parameter(sigma_min, "minimum sigma")?;
        let rate = positive_parameter(rate, "VE exponential rate")?;
        Ok(Self {
            time,
            schedule: Schedule::Ve {
                sigma_min_squared: &sigma_min * &sigma_min,
                twice_rate: 2 * rate,
            },
        })
    }

    /// EDM in the ascending noise-level clock `t = σ ≥ 0` with `g² = 2t`.
    /// This is the unscaled corruption path, not network preconditioning or a sampler.
    pub fn edm(time: Symbol) -> Self {
        Self {
            time,
            schedule: Schedule::Edm,
        }
    }

    /// Straight data-to-noise interpolation `Xₜ = (1−t)X₀ + tZ`,
    /// with independent standard Gaussian `Z`. The marginal kernels allow
    /// `0 ≤ t ≤ 1`; the representing drift and diffusion are singular at `t = 1`.
    pub fn rectified(time: Symbol) -> Self {
        Self {
            time,
            schedule: Schedule::Rectified,
        }
    }

    /// The exact Gaussian corruption from time zero to symbolic time `t`.
    /// The schedule time must lie in its documented domain; use [`Self::transition`]
    /// to check concrete rational times.
    pub fn kernel(&self) -> GaussianKernel {
        self.transition_unchecked(&Expr::integer(0), &Expr::symbol(self.time.name()))
            .expect("nonzero initial signal")
    }

    /// Exact transition of the linear Markov SDE at rational `start ≤ end`.
    /// Equal times give the identity Dirac kernel, including rectified time one.
    pub fn transition(
        &self,
        start: &BigRational,
        end: &BigRational,
    ) -> Result<GaussianKernel, GenerativeError> {
        self.check_time(start)?;
        self.check_time(end)?;
        if end < start {
            return Err(GenerativeError::TimeRange);
        }
        if start == end {
            return Ok(GaussianKernel::new(Expr::integer(1), Expr::integer(0)));
        }
        self.transition_unchecked(
            &Expr::from_rational(start.clone())?,
            &Expr::from_rational(end.clone())?,
        )
    }

    /// The instantaneous Brownian covariance multiplier `g(t)²` per coordinate.
    pub fn diffusion_variance(&self) -> Result<Expr, GenerativeError> {
        Ok(self.coefficients(&Expr::symbol(self.time.name()))?.1)
    }

    /// Builds the forward Itô SDE. It can derive a generator or Fokker–Planck
    /// equation using the existing `symrs-sde` operators.
    pub fn forward_sde(&self, states: &[Symbol]) -> Result<SdeSystem, GenerativeError> {
        let (f, variance) = self.coefficients(&Expr::symbol(self.time.name()))?;
        let drift = states.iter().map(|x| &f * Expr::symbol(x.name())).collect();
        ito_system(states, &self.time, drift, Some(variance))
    }

    /// Builds the time-reversed SDE in the **increasing** clock `u = T − t`.
    /// Its drift is `−f(t)x + g(t)² ∇log pₜ(x)`, evaluated at `t = T − u`.
    /// Reverses the marginal laws when initialized at `p_T`, using the actual
    /// score of the same regular forward diffusion. This is an interior-time
    /// identity (no endpoint assertion for singular drift, covariance, or score).
    /// The terminal clock must be positive and strictly below one for rectified flow.
    pub fn reverse_sde(
        &self,
        states: &[Symbol],
        marginal_score: &[Expr],
        terminal: &BigRational,
        reverse_time: &Symbol,
    ) -> Result<SdeSystem, GenerativeError> {
        self.check_time(terminal)?;
        if terminal.is_zero() || (matches!(self.schedule, Schedule::Rectified) && terminal.is_one())
        {
            return Err(GenerativeError::TimeRange);
        }
        check_dimension(states.len(), marginal_score.len())?;
        if states.contains(&self.time) {
            return Err(GenerativeError::InvalidCoordinates);
        }
        if reverse_time != &self.time
            && marginal_score
                .iter()
                .any(|s| s.contains_symbol(reverse_time))
        {
            return Err(GenerativeError::InvalidCoordinates);
        }
        let t = Expr::from_rational(terminal.clone())? - Expr::symbol(reverse_time.name());
        let forward_clock = Expr::symbol(self.time.name());
        let (f, variance) = self.coefficients(&t)?;
        let drift = states
            .iter()
            .zip(marginal_score)
            .map(|(x, s)| {
                let score = substitute(s, &HashMap::from([(forward_clock.clone(), t.clone())]))?;
                Ok(&variance * score - &f * Expr::symbol(x.name()))
            })
            .collect::<Result<_, GenerativeError>>()?;
        ito_system(states, reverse_time, drift, Some(variance))
    }

    /// Builds the deterministic probability-flow ODE in forward time:
    /// `dX/dt = f(t)X − ½g(t)² ∇log pₜ(X)`.
    /// With the actual marginal score and a well-posed flow it shares the
    /// forward diffusion marginals initialized at the same law.
    pub fn probability_flow(
        &self,
        states: &[Symbol],
        marginal_score: &[Expr],
    ) -> Result<SdeSystem, GenerativeError> {
        check_dimension(states.len(), marginal_score.len())?;
        let (f, variance) = self.coefficients(&Expr::symbol(self.time.name()))?;
        let half_variance = Expr::rational(1, 2)? * variance;
        let drift = states
            .iter()
            .zip(marginal_score)
            .map(|(x, s)| &f * Expr::symbol(x.name()) - &half_variance * s)
            .collect();
        ito_system(states, &self.time, drift, None)
    }

    fn transition_unchecked(
        &self,
        start: &Expr,
        end: &Expr,
    ) -> Result<GaussianKernel, GenerativeError> {
        let (signal, variance) = match &self.schedule {
            Schedule::Vp {
                beta_start,
                beta_delta,
            } => {
                let integral = (end - start)
                    * (beta_start + Expr::rational(1, 2)? * beta_delta * (end + start));
                (exp(Expr::rational(-1, 2)? * &integral), 1 - exp(-integral))
            }
            Schedule::Ve {
                sigma_min_squared,
                twice_rate,
            } => (
                Expr::integer(1),
                sigma_min_squared * (exp_zero(twice_rate * end) - exp_zero(twice_rate * start)),
            ),
            Schedule::Edm => (Expr::integer(1), end * end - start * start),
            Schedule::Rectified => {
                let signal = (1 - end).div(&(1 - start))?;
                let propagated_noise = &signal * start;
                (signal, end * end - &propagated_noise * &propagated_noise)
            }
        };
        Ok(GaussianKernel::new(signal, variance))
    }

    fn coefficients(&self, time: &Expr) -> Result<(Expr, Expr), GenerativeError> {
        Ok(match &self.schedule {
            Schedule::Vp {
                beta_start,
                beta_delta,
            } => {
                let beta = beta_start + beta_delta * time;
                (Expr::rational(-1, 2)? * &beta, beta)
            }
            Schedule::Ve {
                sigma_min_squared,
                twice_rate,
            } => (
                Expr::integer(0),
                twice_rate * sigma_min_squared * exp_zero(twice_rate * time),
            ),
            Schedule::Edm => (Expr::integer(0), 2 * time),
            Schedule::Rectified => {
                let negative_gain = (1 - time).pow_i64(-1)?;
                (-&negative_gain, 2 * time * negative_gain)
            }
        })
    }

    fn check_time(&self, time: &BigRational) -> Result<(), GenerativeError> {
        if time.denom().is_zero() {
            return Err(symrs::ExprError::ZeroDenominator.into());
        }
        if time.is_negative()
            || (matches!(self.schedule, Schedule::Vp { .. } | Schedule::Rectified)
                && time > &BigRational::one())
        {
            return Err(GenerativeError::TimeRange);
        }
        Ok(())
    }
}

pub(super) fn ito_system(
    states: &[Symbol],
    time: &Symbol,
    drift: Vec<Expr>,
    variance: Option<Expr>,
) -> Result<SdeSystem, GenerativeError> {
    let dimension = states.len();
    let diffusion = match variance {
        Some(variance) => {
            let g = Expr::pow_rational(variance, BigRational::new(1.into(), 2.into()))?;
            SymbolicExprMatrix::from_triplets(
                dimension,
                dimension,
                (0..dimension).map(|i| (i, i, g.clone())),
            )?
        }
        None => SymbolicExprMatrix::zeros(dimension, 0)?,
    };
    Ok(SdeSystem::new(
        states.to_vec(),
        time.clone(),
        SdeConvention::Ito,
        drift,
        diffusion,
    )?)
}

fn positive_parameter(
    value: BigRational,
    parameter: &'static str,
) -> Result<Expr, GenerativeError> {
    let expression = Expr::from_rational(value)?;
    if !expression.as_rational().is_some_and(Signed::is_positive) {
        return Err(GenerativeError::NonPositive { parameter });
    }
    Ok(expression)
}

fn exp_zero(argument: Expr) -> Expr {
    if argument.as_rational().is_some_and(Zero::is_zero) {
        return Expr::integer(1).with_conditions(argument.domain_conditions().iter().cloned());
    }
    exp(argument)
}
