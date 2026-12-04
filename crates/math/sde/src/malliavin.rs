//! Exact Itô variational equations and symbolic Malliavin sensitivity weights.

use symrs::math::{exact_not_equal, is_exact_negative, is_exact_positive};
use symrs::{
    DomainCondition, Expr, ExprError, Piecewise, Predicate, PredicateDecision,
    REAL_POSITIVE_DOMAIN_PREDICATE, Symbol, SymbolicExprMatrix, SymbolicMatrixError, substitute,
};
use thiserror::Error;

use super::calculus::{SdeError, check_expression, checked_simplify};
use super::model::SdeSystem;

/// A variational solution or sensitivity weight could not be constructed.
#[derive(Clone, Debug, Eq, PartialEq, Error)]
#[non_exhaustive]
pub enum MalliavinError {
    #[error(transparent)]
    Sde(#[from] SdeError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error("a sensitivity weight requires a strictly positive horizon")]
    NonPositiveHorizon,
    #[error(
        "the initial-state Jacobian must be {states} by {states} and the direction must have {states} entries"
    )]
    DeltaShape { states: usize },
    #[error("the horizon and initial-state direction must not depend on process coordinates")]
    NonConstantDeltaInput,
    #[error("the diffusion must have full row rank for the BEL weight")]
    DegenerateDiffusion,
    #[error("the GBM Vega weight requires nonzero volatility")]
    ZeroVolatility,
}

/// Linear Itô dynamics of the Malliavin derivative with respect to the Brownian drivers.
///
/// With `n` states and `m` drivers, let `Y_t` be the `n × m` matrix whose
/// column `k` is `D_s^k X_t`. Then `Y_t = 0` for `t < s`,
/// `Y_s = σ(s,X_s)`, and for `t > s`:
/// `dY_t = (∂_x b)(t,X_t) Y_t dt + Σ_k (∂_x σ_k)(t,X_t) Y_t dW_t^k`.
/// The same Jacobians govern the initial-state flow Jacobian, with identity
/// initial data instead of a noise-time jump.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MalliavinVariation {
    jump: SymbolicExprMatrix,
    drift_jacobian: SymbolicExprMatrix,
    diffusion_jacobians: Vec<SymbolicExprMatrix>,
    scalar_coordinates: Option<[Symbol; 2]>,
}

impl MalliavinVariation {
    /// Noise-time initial value, in state-by-driver order, to evaluate at `(s, X_s)`.
    #[must_use]
    pub fn jump(&self) -> &SymbolicExprMatrix {
        &self.jump
    }

    /// Jacobian of the Itô drift, with rows for output and columns for input states.
    #[must_use]
    pub fn drift_jacobian(&self) -> &SymbolicExprMatrix {
        &self.drift_jacobian
    }

    /// State Jacobian of each diffusion column, in Brownian-driver order.
    #[must_use]
    pub fn diffusion_jacobians(&self) -> &[SymbolicExprMatrix] {
        &self.diffusion_jacobians
    }

    /// Solves `D_s X_t` exactly for one state and one Brownian driver when
    /// both state Jacobians are independent of process time and state.
    ///
    /// For slopes `a = ∂_x b` and `c = ∂_x σ`, the positive-elapsed branch
    /// is `σ(s,X_s) exp((a-c²/2)(t-s) + c(W_t-W_s))`. At `t = s` it
    /// returns `σ(s,X_s)`, and for `t < s` it is zero. `elapsed` is `t-s`,
    /// `brownian_increment` is `W_t-W_s` on the active interval, and
    /// `state_at_noise_time` and `noise_time` are `X_s` and `s` used in
    /// the jump. Times must be real and on the process interval.
    ///
    /// Returns `None` when the closed form is not recognized. This test is
    /// structural (including domains), not a general affine-identity solver.
    ///
    /// # Errors
    /// If substitution makes the jump undefined, returns an expression error.
    pub fn scalar_affine_derivative(
        &self,
        elapsed: &Expr,
        brownian_increment: &Expr,
        state_at_noise_time: &Expr,
        noise_time: &Expr,
    ) -> Result<Option<Piecewise>, MalliavinError> {
        let Some([state, time]) = &self.scalar_coordinates else {
            return Ok(None);
        };
        let a = scalar_entry(&self.drift_jacobian)?;
        let c = scalar_entry(&self.diffusion_jacobians[0])?;
        if [&a, &c].into_iter().any(|value| {
            value
                .free_symbols_iter()
                .any(|symbol| symbol == state || symbol == time)
        }) {
            return Ok(None);
        }

        check_expression(elapsed)?;
        let zero = Expr::integer(0).with_conditions(elapsed.domain_conditions().iter().cloned());
        if is_exact_negative(elapsed) == PredicateDecision::True {
            return Ok(Some(Piecewise::new([], Some(zero)).expect("no branches")));
        }
        check_expression(brownian_increment)?;
        check_expression(state_at_noise_time)?;
        check_expression(noise_time)?;
        #[expect(clippy::mutable_key_type, reason = "Expr only caches its derived hash")]
        let replacements = [
            (Expr::symbol(state.name()), state_at_noise_time.clone()),
            (Expr::symbol(time.name()), noise_time.clone()),
        ]
        .into_iter()
        .collect();
        let jump = substitute(&scalar_entry(&self.jump)?, &replacements)?;
        let rate = Expr::add([a, Expr::mul([minus_half(), Expr::pow(c.clone(), 2)?])]);
        let exponent = Expr::add([
            Expr::mul([rate, elapsed.clone()]),
            Expr::mul([c, brownian_increment.clone()]),
        ]);
        let evolved = checked_simplify(Expr::mul([jump.clone(), Expr::apply("exp", [exponent])]))?;
        let branches = [
            (evolved, Predicate::positive(elapsed.clone())),
            (jump, Predicate::nonnegative(elapsed.clone())),
        ];
        Ok(Some(
            Piecewise::new(branches, Some(zero)).expect("two branches"),
        ))
    }
}

/// A directional Bismut–Elworthy–Li Delta weight, represented by its Itô integrand.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BelDeltaWeight {
    integrand: SymbolicExprMatrix,
}

impl BelDeltaWeight {
    /// Returns the `m × 1` integrand; take its scalar Itô integral against
    /// the `m` Brownian drivers over the horizon to obtain the weight.
    #[must_use]
    pub fn integrand(&self) -> &SymbolicExprMatrix {
        &self.integrand
    }
}

/// Linearizes an Itô diffusion (converting a Stratonovich input first).
///
/// This is a symbolic variational equation, assuming the coefficients and
/// solution admit Malliavin differentiation, for example smooth globally
/// Lipschitz coefficients with bounded state derivatives. It does not
/// certify existence or stochastic integrability.
///
/// # Errors
/// Returns [`SdeError`] if conversion, symbolic differentiation, or
/// bounded matrix construction fails.
pub fn malliavin_variation(system: &SdeSystem) -> Result<MalliavinVariation, SdeError> {
    let (jump, drift_jacobian, diffusion_jacobians) = system.ito_linearization()?;
    Ok(MalliavinVariation {
        jump,
        drift_jacobian,
        diffusion_jacobians,
        scalar_coordinates: system.scalar_coordinates(),
    })
}

/// Builds the BEL initial-state Delta weight in a fixed direction `v`.
///
/// For `T > 0`, the integrand at time `u` is
/// `σ(u,X_u)ᵀ (σ(u,X_u) σ(u,X_u)ᵀ)⁻¹ J_u v / T`, where the supplied
/// `initial_state_jacobian` is the actual flow derivative `J_u = ∂X_u/∂X_0`.
/// Under the BEL hypotheses, the directional derivative of `E[f(X_T)]`
/// is `E[f(X_T) weight]` for terminal payoffs in the applicable class.
///
/// The caller must ensure a differentiable stochastic flow with invertible
/// flow Jacobian, deterministic `T` and `v`,
/// full row rank along the path, square-integrability of the adapted
/// integrand, and the payoff/integrability conditions for the identity.
///
/// # Errors
/// An identically singular covariance or a provably nonpositive horizon is
/// rejected; symbolic nonsingularity and positivity are retained as domain
/// restrictions. Matrix inversion uses the bounded symbolic rational field
/// and may return additional pivot restrictions. This is not a parameter Vega weight.
/// A mismatched shape or a direction or horizon that depends on a process
/// coordinate is also rejected.
pub fn bel_delta_weight(
    system: &SdeSystem,
    initial_state_jacobian: &SymbolicExprMatrix,
    direction: &[Expr],
    horizon: &Expr,
) -> Result<BelDeltaWeight, MalliavinError> {
    let (n, drivers) = system.dimensions();
    if initial_state_jacobian.shape() != (n, n) || direction.len() != n {
        return Err(MalliavinError::DeltaShape { states: n });
    }
    if drivers < n {
        return Err(MalliavinError::DegenerateDiffusion);
    }
    for value in direction.iter().chain(std::iter::once(horizon)) {
        check_expression(value)?;
        if system.depends_on_coordinates(value) {
            return Err(MalliavinError::NonConstantDeltaInput);
        }
    }
    let reciprocal = reciprocal_horizon(horizon)?;
    let scaled_direction = SymbolicExprMatrix::from_rows(
        direction
            .iter()
            .map(|value| vec![Expr::mul([value.clone(), reciprocal.clone()])])
            .collect(),
    )
    .map_err(SdeError::from)?;
    let tangent = initial_state_jacobian
        .mul(&scaled_direction)
        .map_err(SdeError::from)?;
    let integrand = match system.solve_noise_lift(&tangent) {
        Err(SymbolicMatrixError::Singular) => return Err(MalliavinError::DegenerateDiffusion),
        result => result.map_err(SdeError::from)?,
    };
    Ok(BelDeltaWeight { integrand })
}

/// Returns the exact Vega weight for scalar geometric Brownian motion.
///
/// For `dX = μ X dt + σ X dW`, fixed `μ`, `σ != 0`, `X_0 > 0`,
/// and `T > 0`, the weight for `∂_σ E[f(X_T)]` is
/// `(ΔW²/T - 1)/σ - ΔW`, where `ΔW = W_T-W_0`. The terminal payoff
/// must have no explicit volatility dependence, and the likelihood-ratio
/// differentiation under expectation must be justified.
///
/// This is the lognormal likelihood-ratio score. Equivalently, since
/// `∂_σ X_T = X_T(ΔW-σT)` and `D_u X_T = σ X_T` on `[0,T]`, it is the
/// Skorohod divergence of the constant-in-`u` anticipative process
/// `(ΔW-σT)/(σT)`. The term `-1/σ` is the divergence correction.
/// It is not the adapted Delta BEL weight or a general parameter Vega formula.
///
/// # Errors
/// Returns an error for provably zero volatility, a provably nonpositive
/// horizon, or an expression exceeding the symbolic size limits. Unknown
/// nondegeneracy and positivity become domain restrictions.
pub fn gbm_vega_weight(
    volatility: &Expr,
    horizon: &Expr,
    brownian_increment: &Expr,
) -> Result<Expr, MalliavinError> {
    check_expression(horizon)?;
    check_expression(volatility)?;
    check_expression(brownian_increment)?;
    if volatility.is_zero()
        || exact_not_equal(volatility, &Expr::integer(0)) == PredicateDecision::False
    {
        return Err(MalliavinError::ZeroVolatility);
    }
    let reciprocal = reciprocal_horizon(horizon)?;
    let centered_square = Expr::add([
        Expr::mul([Expr::pow(brownian_increment.clone(), 2)?, reciprocal]),
        Expr::integer(-1),
    ]);
    Ok(checked_simplify(Expr::add([
        Expr::mul([centered_square, Expr::pow(volatility.clone(), -1)?]),
        Expr::mul([Expr::integer(-1), brownian_increment.clone()]),
    ]))?)
}

fn scalar_entry(matrix: &SymbolicExprMatrix) -> Result<Expr, SdeError> {
    Ok(matrix
        .entry(0, 0)?
        .with_conditions(matrix.domain_conditions().iter().cloned()))
}

fn minus_half() -> Expr {
    Expr::rational(-1, 2).expect("nonzero constant denominator")
}

fn reciprocal_horizon(horizon: &Expr) -> Result<Expr, MalliavinError> {
    let sign = is_exact_positive(horizon);
    if horizon.is_zero() || sign == PredicateDecision::False {
        return Err(MalliavinError::NonPositiveHorizon);
    }
    let inverse = Expr::pow(horizon.clone(), -1)?;
    Ok(if sign == PredicateDecision::Unknown {
        inverse.with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [horizon.clone()],
        ))
    } else {
        inverse
    })
}

#[cfg(test)]
mod tests;
