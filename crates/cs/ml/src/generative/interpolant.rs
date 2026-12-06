//! Conditional flow matching and stochastic-interpolant marginal dynamics.

use symrs::{Expr, Symbol, differentiate};
use symrs_sde::SdeSystem;

use super::diffusion::ito_system;
use super::{GenerativeError, check_dimension};

/// Noisy interpolation `Xₜ = I(t,X₀,X₁) + γ(t)Z`, with `Z ∼ N(0,I)`
/// independent of the endpoint coupling. Curve expressions hold the endpoint
/// coordinates fixed when differentiated; noise and state symbols must be distinct
/// from those endpoint coordinates. All coefficients are real.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StochasticInterpolant {
    time: Symbol,
    curve: Vec<Expr>,
    gamma: Expr,
    curve_velocity: Vec<Expr>,
    gamma_velocity: Expr,
}

impl StochasticInterpolant {
    /// Constructs an interpolant and differentiates its deterministic and noise curves.
    /// For an endpoint-preserving interpolant on `[0,1]`, callers must supply
    /// `I(0,x₀,x₁)=x₀`, `I(1,x₀,x₁)=x₁`, and `γ(0)=γ(1)=0`.
    pub fn new(time: Symbol, curve: Vec<Expr>, gamma: Expr) -> Result<Self, GenerativeError> {
        check_dimension(curve.len(), curve.len())?;
        let curve_velocity = curve
            .iter()
            .map(|x| differentiate(x, &time))
            .collect::<Result<_, _>>()?;
        let gamma_velocity = differentiate(&gamma, &time)?;
        Ok(Self {
            time,
            curve,
            gamma,
            curve_velocity,
            gamma_velocity,
        })
    }

    /// Builds the straight interpolation with optional independent Gaussian bridge
    /// noise `γ(t)Z`. Set `γ = 0` for the straight rectified-flow training path.
    pub fn linear(
        time: Symbol,
        initial: &[Expr],
        terminal: &[Expr],
        gamma: Expr,
    ) -> Result<Self, GenerativeError> {
        check_dimension(initial.len(), terminal.len())?;
        if initial
            .iter()
            .chain(terminal)
            .any(|x| x.contains_symbol(&time))
        {
            return Err(GenerativeError::InvalidCoordinates);
        }
        let t = Expr::symbol(time.name());
        let curve = initial
            .iter()
            .zip(terminal)
            .map(|(x, y)| (1 - &t) * x + &t * y)
            .collect();
        Self::new(time, curve, gamma)
    }

    /// Returns `(I + γZ, ∂ₜI + γ′Z)` for the **same fixed** noise draw.
    /// The square-loss flow-matching minimizer given `Xₜ` is the conditional
    /// expectation of this velocity when the latter is square-integrable.
    pub fn sample_and_velocity(
        &self,
        noise: &[Expr],
    ) -> Result<(Vec<Expr>, Vec<Expr>), GenerativeError> {
        check_dimension(self.curve.len(), noise.len())?;
        if noise.iter().any(|z| z.contains_symbol(&self.time)) {
            return Err(GenerativeError::InvalidCoordinates);
        }
        Ok(self
            .curve
            .iter()
            .zip(&self.curve_velocity)
            .zip(noise)
            .map(|((x, dx), z)| (x + &self.gamma * z, dx + &self.gamma_velocity * z))
            .unzip())
    }

    /// Returns the velocity conditioned on the endpoints and observed position,
    /// `∂ₜI + (γ′/γ)(x−I)`. Requires `γ ≠ 0`; averaging this field against the
    /// endpoint posterior gives the marginal flow. Use the fixed-draw target
    /// for the degenerate straight path (`γ = 0`).
    pub fn conditional_velocity(&self, observed: &[Expr]) -> Result<Vec<Expr>, GenerativeError> {
        check_dimension(self.curve.len(), observed.len())?;
        let rate = self.gamma_velocity.div(&self.gamma)?;
        Ok(self
            .curve
            .iter()
            .zip(&self.curve_velocity)
            .zip(observed)
            .map(|((x, dx), observed)| dx + &rate * (observed - x))
            .collect())
    }

    /// Constructs the forward diffusion with drift `b + ε s` and covariance
    /// `2ε I` (the ODE when `ε = 0`). For a smooth positive density with score
    /// `s = ∇log p` and current velocity `b` from this interpolant, it solves
    /// the same continuity equation: the extra drift cancels the diffusive flux.
    /// The scalar diffusivity `ε` must be nonnegative and may depend on
    /// time and parameters only.
    pub fn marginal_dynamics(
        &self,
        states: &[Symbol],
        velocity: &[Expr],
        score: &[Expr],
        diffusivity: &Expr,
    ) -> Result<SdeSystem, GenerativeError> {
        for n in [states.len(), velocity.len(), score.len()] {
            check_dimension(self.curve.len(), n)?;
        }
        if diffusivity
            .free_symbols_iter()
            .any(|symbol| states.contains(symbol))
        {
            return Err(GenerativeError::InvalidCoordinates);
        }
        let variance = if diffusivity
            .as_rational()
            .is_some_and(num_traits::Zero::is_zero)
        {
            None
        } else {
            Some(2 * diffusivity)
        };
        let drift = velocity
            .iter()
            .zip(score)
            .map(|(b, s)| b + diffusivity * s)
            .collect();
        ito_system(states, &self.time, drift, variance)
    }
}
