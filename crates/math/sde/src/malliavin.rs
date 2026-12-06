//! Exact Itô variational equations and symbolic Malliavin sensitivity weights.

use symrs::math::{DefiniteIntegralBound, definite_integral_with_bounds};
use symrs::math::{exact_not_equal, is_exact_negative, is_exact_positive};
use symrs::{
    Assumptions, DomainCondition, Expr, ExprError, Piecewise, Predicate, PredicateDecision,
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

    /// Solves `D_s X_t` for one state and one Brownian driver when the state
    /// Jacobians are state-independent and the diffusion slope is time-independent.
    ///
    /// For slopes `a = ∂_x b` and `c = ∂_x σ`, the active branch is
    /// `σ(s,X_s) exp(∫ₛᵗ a(u) du - c²(t-s)/2 + c(W_t-W_s))`.
    /// At `t = s` it returns `σ(s,X_s)`, and for `t < s` it is zero.
    /// `elapsed` and `brownian_increment` are measured from noise time `s`;
    /// `state_at_noise_time` is `X_s`. Times must be real and on the process interval.
    ///
    /// Returns `None` when the structure is not recognized or a time-dependent
    /// slope has no certified finite integral on the supplied interval.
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
        if a.contains_symbol(state) || c.contains_symbol(state) || c.contains_symbol(time) {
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
        let Some(integrated_rate) = integrate_variation_rate(&rate, time, noise_time, elapsed)?
        else {
            return Ok(None);
        };
        let exponent = Expr::add([integrated_rate, Expr::mul([c, brownian_increment.clone()])]);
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

fn integrate_variation_rate(
    rate: &Expr,
    time: &Symbol,
    noise_time: &Expr,
    elapsed: &Expr,
) -> Result<Option<Expr>, MalliavinError> {
    if !rate.contains_symbol(time) || elapsed.is_zero() {
        return Ok(Some(Expr::mul([rate.clone(), elapsed.clone()])));
    }
    let end = Expr::add([noise_time.clone(), elapsed.clone()]);
    let integration_coordinate = (0..)
        .map(|index| Symbol::new(format!("symrs::sde::integration_time_{index}")))
        .find(|candidate| {
            ![rate, noise_time, &end]
                .iter()
                .any(|e| e.contains_symbol(candidate))
        })
        .expect("only finitely many symbols are in use");
    let rate = substitute(
        rate,
        &[(
            Expr::symbol(time.name()),
            Expr::symbol(integration_coordinate.name()),
        )]
        .into_iter()
        .collect(),
    )?;
    Ok(definite_integral_with_bounds(
        &rate,
        &integration_coordinate,
        DefiniteIntegralBound::Finite(noise_time),
        DefiniteIntegralBound::Finite(&end),
        &Assumptions::new(),
    )
    .ok())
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
mod tests {
    use symrs::math::{Assumptions, PiecewiseEvaluation};
    use symrs::{RationalFunction, differentiate};

    use super::*;

    use crate::SdeConvention;
    #[test]
    fn rectangular_stratonovich_variation_uses_ito_jacobians_and_driver_order() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let noise = matrix(vec![
            vec![x.clone(), int(0), int(2)],
            vec![y.clone(), x.clone(), int(0)],
        ]);
        let system = SdeSystem::new(
            vec![Symbol::new("x"), Symbol::new("y")],
            Symbol::new("t"),
            SdeConvention::Stratonovich,
            vec![Expr::mul([x.clone(), y.clone()]), int(0)],
            noise.clone(),
        )
        .unwrap();
        let variation = malliavin_variation(&system).unwrap();
        assert_eq!(variation.jump(), &noise);
        assert_eq!(
            variation.drift_jacobian(),
            &matrix(vec![
                vec![Expr::add([y, frac(1, 2)]), x],
                vec![int(0), frac(1, 2)],
            ])
        );
        assert_eq!(
            variation.diffusion_jacobians(),
            &[
                SymbolicExprMatrix::identity(2).unwrap(),
                matrix(vec![vec![int(0), int(0)], vec![int(1), int(0)]]),
                SymbolicExprMatrix::zeros(2, 2).unwrap(),
            ]
        );
    }

    #[test]
    fn deterministic_variation_has_no_brownian_columns() {
        let system = SdeSystem::new(
            vec![Symbol::new("x")],
            Symbol::new("t"),
            SdeConvention::Ito,
            vec![Expr::symbol("x")],
            SymbolicExprMatrix::zeros(1, 0).unwrap(),
        )
        .unwrap();
        let variation = malliavin_variation(&system).unwrap();
        assert_eq!(variation.jump().shape(), (1, 0));
        assert!(variation.diffusion_jacobians().is_empty());
        assert_eq!(
            bel_delta_weight(
                &system,
                &SymbolicExprMatrix::identity(1).unwrap(),
                &[int(1)],
                &int(1),
            ),
            Err(MalliavinError::DegenerateDiffusion),
        );
    }

    #[test]
    fn ou_derivative_has_exponential_decay_and_exact_time_cutoff() {
        let k = Expr::symbol("kappa");
        let sigma = Expr::symbol("sigma");
        let drift = Expr::mul([
            k.clone(),
            Expr::add([
                Expr::symbol("mean"),
                Expr::mul([int(-1), Expr::symbol("x")]),
            ]),
        ]);
        let variation = malliavin_variation(&scalar(drift, sigma.clone())).unwrap();
        let ds = |elapsed: &Expr| {
            variation
                .scalar_affine_derivative(elapsed, &Expr::symbol("dw"), &int(3), &int(4))
                .unwrap()
                .unwrap()
        };
        let elapsed = Expr::symbol("dt");
        assert_eq!(
            ds(&elapsed).branches()[0].value,
            Expr::mul([
                sigma.clone(),
                Expr::apply("exp", [Expr::mul([int(-1), k, elapsed])])
            ]),
        );
        assert_eq!(selected(&ds(&int(0))), sigma);
        assert_eq!(selected(&ds(&int(-1))), int(0));
    }

    #[test]
    fn gbm_derivative_has_ito_exponential_times_the_current_noise_jump() {
        let x = Expr::symbol("x");
        let r = Expr::symbol("mu");
        let sigma = Expr::symbol("sigma");
        let elapsed = Expr::symbol("dt");
        let dw = Expr::symbol("dw");
        let xs = Expr::symbol("x_s");
        let model = scalar(
            Expr::mul([r.clone(), x.clone()]),
            Expr::mul([sigma.clone(), x]),
        );
        let derivative = malliavin_variation(&model)
            .unwrap()
            .scalar_affine_derivative(&elapsed, &dw, &xs, &Expr::symbol("s"))
            .unwrap()
            .unwrap();
        let expected_exponent = Expr::add([
            Expr::mul([
                Expr::add([r, Expr::mul([frac(-1, 2), pow(sigma.clone(), 2)])]),
                elapsed,
            ]),
            Expr::mul([sigma.clone(), dw]),
        ]);
        assert_eq!(
            derivative.branches()[0].value,
            Expr::mul([
                sigma.clone(),
                xs.clone(),
                Expr::apply("exp", [expected_exponent])
            ]),
        );
        assert_eq!(derivative.branches()[1].value, Expr::mul([sigma, xs]));
        assert_eq!(derivative.default(), Some(&int(0)));
    }

    #[test]
    fn closed_form_substitutes_noise_time_without_changing_terminal_time() {
        let current_time = Expr::symbol("t");
        let noise_time = Expr::symbol("s");
        let diffusion = Expr::add([Expr::symbol("x"), current_time.clone()]);
        let elapsed = Expr::add([current_time, Expr::mul([int(-1), noise_time.clone()])]);
        let solution = malliavin_variation(&scalar(int(0), diffusion))
            .unwrap()
            .scalar_affine_derivative(&elapsed, &Expr::symbol("dw"), &int(3), &noise_time)
            .unwrap()
            .unwrap();
        assert_eq!(
            solution.branches()[0].condition,
            Predicate::positive(elapsed)
        );
        assert_eq!(
            solution.branches()[1].value,
            Expr::add([int(3), noise_time])
        );
    }

    #[test]
    fn closed_form_rejects_state_dependence_path_guards_and_time_varying_noise_slopes() {
        let x = Expr::symbol("x");
        let state_guard = DomainCondition::NonZero(x.clone());
        for drift in [pow(x.clone(), 2), x.with_domain_condition(state_guard)] {
            let variation = malliavin_variation(&scalar(drift, int(1))).unwrap();
            assert_eq!(
                variation
                    .scalar_affine_derivative(&int(1), &int(1), &int(1), &int(1))
                    .unwrap(),
                None,
            );
        }
        let diffusion = Expr::mul([Expr::symbol("t"), Expr::symbol("x")]);
        let variation = malliavin_variation(&scalar(int(0), diffusion)).unwrap();
        assert_eq!(
            variation
                .scalar_affine_derivative(&int(1), &int(1), &int(1), &int(1))
                .unwrap(),
            None,
        );
    }

    #[test]
    fn time_varying_drift_slope_is_integrated_from_the_noise_time() {
        let time = Expr::symbol("t");
        let drift = Expr::mul([time.clone(), Expr::symbol("x")]);
        let variation = malliavin_variation(&scalar(drift, int(1))).unwrap();
        let solution = |elapsed, noise_time| {
            variation
                .scalar_affine_derivative(&elapsed, &int(0), &int(0), &noise_time)
                .unwrap()
                .unwrap()
        };
        assert_eq!(
            selected(&solution(int(1), int(2))),
            Expr::apply("exp", [frac(5, 2)])
        );
        assert_eq!(selected(&solution(int(0), int(2))), int(1));
        assert_eq!(selected(&solution(int(-1), int(2))), int(0));
        let from_zero = solution(time.clone(), int(0));
        let expected = Expr::apply("exp", [Expr::mul([frac(1, 2), pow(time.clone(), 2)])]);
        assert_eq!(from_zero.branches()[0].value, expected);

        let singular_drift = Expr::mul([Expr::symbol("x"), Expr::pow(time, -1).unwrap()]);
        let variation = malliavin_variation(&scalar(singular_drift, int(1))).unwrap();
        assert_eq!(
            variation
                .scalar_affine_derivative(&int(2), &int(0), &int(0), &int(-1))
                .unwrap(),
            None
        );
    }

    #[test]
    fn guarded_implicit_zero_noise_preserves_the_variation_domain() {
        let condition = DomainCondition::NonZero(Expr::symbol("p"));
        let model = scalar(int(0), int(0).with_domain_condition(condition.clone()));
        let variation = malliavin_variation(&model).unwrap();
        assert_eq!(
            variation.jump().domain_conditions(),
            std::slice::from_ref(&condition)
        );
        assert_eq!(
            variation.diffusion_jacobians()[0].domain_conditions(),
            &[condition]
        );
    }

    #[test]
    fn bel_delta_uses_a_right_inverse_for_rectangular_noise() {
        let system = SdeSystem::new(
            vec![Symbol::new("x"), Symbol::new("y")],
            Symbol::new("t"),
            SdeConvention::Ito,
            vec![Expr::symbol("y"), int(0)],
            matrix(vec![
                vec![int(2), int(0), int(2)],
                vec![int(0), int(2), int(0)],
            ]),
        )
        .unwrap();
        let jacobian_at_one = matrix(vec![vec![int(1), int(1)], vec![int(0), int(1)]]);
        let weight =
            bel_delta_weight(&system, &jacobian_at_one, &[int(3), int(-1)], &int(2)).unwrap();
        assert_eq!(
            weight.integrand(),
            &matrix(vec![vec![frac(1, 4)], vec![frac(-1, 4)], vec![frac(1, 4)]])
        );
    }

    #[test]
    fn bel_delta_rejects_bad_rank_shape_time_and_path_dependent_direction() {
        let id = SymbolicExprMatrix::identity(1).unwrap();
        let zero_noise = scalar(int(0), int(0));
        assert_eq!(
            bel_delta_weight(&zero_noise, &id, &[int(1)], &int(1)),
            Err(MalliavinError::DegenerateDiffusion),
        );
        let one_noise = scalar(int(0), int(1));
        assert_eq!(
            bel_delta_weight(&one_noise, &id, &[], &int(1)),
            Err(MalliavinError::DeltaShape { states: 1 })
        );
        assert_eq!(
            bel_delta_weight(&one_noise, &id, &[int(1)], &int(0)),
            Err(MalliavinError::NonPositiveHorizon)
        );
        assert_eq!(
            bel_delta_weight(&one_noise, &id, &[Expr::symbol("x")], &int(1)),
            Err(MalliavinError::NonConstantDeltaInput),
        );
    }

    #[test]
    fn bel_delta_retains_non_degeneracy_and_positive_horizon_even_for_zero_direction() {
        let sigma = Expr::symbol("sigma");
        let horizon = Expr::symbol("T");
        let system = scalar(int(0), sigma.clone());
        let identity = SymbolicExprMatrix::identity(1).unwrap();
        let result = bel_delta_weight(&system, &identity, &[int(0)], &horizon).unwrap();
        let conditions = result.integrand().domain_conditions();
        assert!(conditions.iter().any(|condition| matches!(condition, DomainCondition::NonZero(value) if value.contains_symbol(&Symbol::new("sigma")))));
        assert!(conditions.contains(&DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [horizon]
        )));
        assert_eq!(result.integrand().entry(0, 0).unwrap(), int(0));
    }

    #[test]
    fn gbm_vega_matches_the_lognormal_score_at_fixed_terminal_value() {
        let sigma = Expr::symbol("sigma");
        let horizon = Expr::symbol("T");
        let w = Expr::symbol("w");
        let log_return = Expr::symbol("log_return");
        let mean = Expr::mul([
            Expr::add([
                Expr::symbol("mu"),
                Expr::mul([frac(-1, 2), pow(sigma.clone(), 2)]),
            ]),
            horizon.clone(),
        ]);
        let residual = Expr::add([log_return.clone(), Expr::mul([int(-1), mean.clone()])]);
        let log_density_at_fixed_value = Expr::mul([
            int(-1),
            Expr::add([
                Expr::apply("log", [sigma.clone()]),
                Expr::mul([
                    frac(1, 2),
                    pow(residual, 2),
                    pow(sigma.clone(), -2),
                    pow(horizon.clone(), -1),
                ]),
            ]),
        ]);
        let score = differentiate(&log_density_at_fixed_value, &Symbol::new("sigma")).unwrap();
        let at_path = substitute(
            &score,
            &[(
                log_return,
                Expr::add([mean, Expr::mul([sigma.clone(), w.clone()])]),
            )]
            .into_iter()
            .collect(),
        )
        .unwrap();
        let actual = gbm_vega_weight(&sigma, &horizon, &w).unwrap();
        assert_eq!(
            RationalFunction::from_expr_algebraic(&actual).unwrap(),
            RationalFunction::from_expr_algebraic(&at_path).unwrap()
        );
        assert!(
            actual
                .domain_conditions()
                .contains(&DomainCondition::NonZero(sigma))
        );
        assert!(
            actual
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [horizon]
                ))
        );
    }

    #[test]
    fn vega_rejects_invalid_inputs_and_keeps_the_skorohod_correction() {
        assert_eq!(
            gbm_vega_weight(&int(0), &int(1), &int(0)),
            Err(MalliavinError::ZeroVolatility)
        );
        assert_eq!(
            gbm_vega_weight(&int(1), &int(-1), &int(0)),
            Err(MalliavinError::NonPositiveHorizon)
        );
        assert_eq!(
            gbm_vega_weight(&frac(1, 2), &int(4), &int(0)).unwrap(),
            int(-2)
        );
    }

    fn selected(solution: &Piecewise) -> Expr {
        let PiecewiseEvaluation::Selected { value, .. } = solution.evaluate(&Assumptions::new())
        else {
            panic!("expected a decided time branch");
        };
        value
    }

    fn scalar(drift: Expr, diffusion: Expr) -> SdeSystem {
        SdeSystem::scalar(
            Symbol::new("x"),
            Symbol::new("t"),
            SdeConvention::Ito,
            drift,
            diffusion,
        )
        .unwrap()
    }

    fn matrix(rows: Vec<Vec<Expr>>) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(rows).unwrap()
    }

    fn int(value: i64) -> Expr {
        Expr::integer(value)
    }

    fn frac(num: i64, den: i64) -> Expr {
        Expr::rational(num, den).unwrap()
    }

    fn pow(base: Expr, exponent: i64) -> Expr {
        Expr::pow(base, exponent).unwrap()
    }
}
