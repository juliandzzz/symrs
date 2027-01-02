//! Overdamped Langevin dynamics and its Euler and Metropolis-adjusted proposals.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::math::{DifferentiationError, SymbolicMatrixError};
use symrs::{
    Expr, ExprError, Symbol, SymbolicExprMatrix, abs, differentiate, exp, ln, pi, substitute,
};
use symrs_sde::{SdeConvention, SdeError, SdeSystem};
use thiserror::Error;

/// The time-homogeneous, isotropic diffusion `dX = -grad U(X) dt + sqrt(2T) dW`.
#[derive(Clone, Debug)]
pub struct OverdampedLangevin {
    states: Vec<Symbol>,
    potential: Expr,
    temperature: BigRational,
    drift: Vec<Expr>,
    diffusion: SdeSystem,
}

/// An ordered pair of states scored by a single Langevin proposal kernel.
#[derive(Clone, Debug)]
pub struct MalaTransition {
    log_normalizer: Expr,
    forward_log_weight: Expr,
    reverse_log_weight: Expr,
    from_log_target: Expr,
    to_log_target: Expr,
}

/// The exact Gaussian invariant variance of stable scalar Ornstein–Uhlenbeck ULA.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OuUlaStationarity {
    target_variance: BigRational,
    stationary_variance: BigRational,
}

/// Failure to construct a Langevin model, proposal, or exact stationary variance.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum LangevinError {
    /// A finite strictly positive rational is required.
    #[error("{0} must be a positive rational")]
    NonPositiveParameter(&'static str),
    /// The potential or its domain restrictions refer to the SDE time coordinate.
    #[error("the potential must not depend on the time coordinate")]
    TimeDependentPotential,
    /// At least one of the proposed endpoints has the wrong dimension.
    #[error("both proposal endpoints need dimension {expected} (got {from} and {to})")]
    EndpointShape {
        /// Dimension of the Langevin model.
        expected: usize,
        /// Dimension of the starting point.
        from: usize,
        /// Dimension of the proposed point.
        to: usize,
    },
    /// The scalar Euler coefficient has magnitude at least one.
    #[error("scalar OU stationarity requires 0 < step * curvature < 2")]
    UnstableOuStep,
    /// The potential could not be differentiated.
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    /// Constructing or substituting a symbolic expression failed.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Constructing the noise matrix failed.
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    /// Constructing the continuous diffusion failed.
    #[error(transparent)]
    Sde(#[from] SdeError),
}

impl OverdampedLangevin {
    /// Constructs the diffusion at strictly positive rational temperature `T`.
    ///
    /// Fix all parameters other than the state coordinates to real values. The
    /// caller must ensure that `U` is finite and continuously differentiable on
    /// `R^d` (`C²` for a classical forward equation); this constructor computes
    /// the formal gradient, not a smoothness or global-domain certificate.
    ///
    /// # Errors
    /// Rejects invalid SDE coordinates, a nonpositive temperature, or a
    /// time-dependent potential. Symbolic differentiation and construction can fail.
    pub fn new(
        states: Vec<Symbol>,
        time: Symbol,
        potential: Expr,
        temperature: BigRational,
    ) -> Result<Self, LangevinError> {
        let temperature = positive_rational(temperature, "temperature")?;
        if potential.contains_symbol(&time) {
            return Err(LangevinError::TimeDependentPotential);
        }
        let drift = states
            .iter()
            .map(|state| differentiate(&potential, state).map(std::ops::Neg::neg))
            .collect::<Result<Vec<_>, _>>()?;
        let volatility = Expr::pow_rational(
            Expr::from_normalized_rational(&temperature * BigRational::from_integer(2.into())),
            BigRational::new(1.into(), 2.into()),
        )?;
        let dimension = states.len();
        let noise = SymbolicExprMatrix::from_triplets(
            dimension,
            dimension,
            (0..dimension).map(|i| (i, i, volatility.clone())),
        )?;
        let diffusion = SdeSystem::new(
            states.clone(),
            time,
            SdeConvention::Ito,
            drift.clone(),
            noise,
        )?;
        Ok(Self {
            states,
            potential,
            temperature,
            drift,
            diffusion,
        })
    }

    /// The Itô model, including its generator and Fokker–Planck equation.
    pub fn diffusion(&self) -> &SdeSystem {
        &self.diffusion
    }

    /// Scores both directions of the exact Gaussian Euler proposal
    /// `q(y|x) = N(y; x - h grad U(x), 2Th I)` for the same rational step `h`.
    ///
    /// Endpoint coordinates must be finite and real; symbolic endpoints are
    /// interpreted under that hypothesis. This operation does not require the
    /// target to be normalizable. See [`MalaTransition::unnormalized_accepted_flux`]
    /// for the condition under which it defines a stationary probability law.
    ///
    /// # Errors
    /// Rejects a nonpositive step or incorrectly sized endpoints and propagates
    /// symbolic substitution errors.
    pub fn mala_transition(
        &self,
        from: &[Expr],
        to: &[Expr],
        step: BigRational,
    ) -> Result<MalaTransition, LangevinError> {
        let step = positive_rational(step, "step")?;
        let dimension = self.states.len();
        if from.len() != dimension || to.len() != dimension {
            return Err(LangevinError::EndpointShape {
                expected: dimension,
                from: from.len(),
                to: to.len(),
            });
        }
        let four_th = BigRational::from_integer(4.into()) * &self.temperature * &step;
        let log_normalizer = Expr::mul([
            Expr::from_normalized_rational(BigRational::new(
                -num_bigint::BigInt::from(dimension),
                2.into(),
            )),
            ln(Expr::mul([
                Expr::from_normalized_rational(four_th.clone()),
                pi(),
            ])),
        ]);
        let log_weight_scale = Expr::from_normalized_rational(-four_th.recip());
        let log_target_scale = Expr::from_normalized_rational(-self.temperature.recip());
        let step = Expr::from_normalized_rational(step);
        let (forward_log_weight, from_log_target) =
            self.transition_terms(from, to, &step, &log_weight_scale, &log_target_scale)?;
        let (reverse_log_weight, to_log_target) =
            self.transition_terms(to, from, &step, &log_weight_scale, &log_target_scale)?;
        Ok(MalaTransition {
            log_normalizer,
            forward_log_weight,
            reverse_log_weight,
            from_log_target,
            to_log_target,
        })
    }

    fn transition_terms(
        &self,
        from: &[Expr],
        to: &[Expr],
        step: &Expr,
        log_weight_scale: &Expr,
        log_target_scale: &Expr,
    ) -> Result<(Expr, Expr), ExprError> {
        let at_from = |value: &Expr| {
            substitute(
                value,
                &self
                    .states
                    .iter()
                    .zip(from)
                    .map(|(state, value)| (Expr::symbol(state.name()), value.clone()))
                    .collect(),
            )
        };
        let squared_displacement = self
            .drift
            .iter()
            .zip(from)
            .zip(to)
            .map(|((drift, x), y)| {
                let displacement = Expr::add([y.clone(), -x, -(step * at_from(drift)?)]);
                Expr::pow(displacement, 2)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((
            Expr::mul([log_weight_scale.clone(), Expr::add(squared_displacement)]),
            Expr::mul([log_target_scale.clone(), at_from(&self.potential)?]),
        ))
    }
}

impl MalaTransition {
    /// Returns `(log q(y|x), log q(x|y))`, including Gaussian normalization.
    pub fn proposal_log_densities(&self) -> (Expr, Expr) {
        (
            Expr::add([self.log_normalizer.clone(), self.forward_log_weight.clone()]),
            Expr::add([self.log_normalizer.clone(), self.reverse_log_weight.clone()]),
        )
    }

    /// Returns `log(r)` for `r = exp((U(x)-U(y))/T) q(x|y)/q(y|x)`.
    pub fn log_hastings_ratio(&self) -> Expr {
        let (forward, reverse) = self.log_joint_weights();
        reverse - forward
    }

    /// Returns the log acceptance probability `min(0, log(r))`.
    pub fn log_acceptance(&self) -> Expr {
        minimum(Expr::integer(0), self.log_hastings_ratio())
    }

    /// Returns `1 - alpha(x,y)`, the rejection probability conditional on `y`.
    /// The holding mass at `x` integrates this against `q(y|x) dy`.
    pub fn rejection_probability(&self) -> Expr {
        1 - exp(self.log_acceptance())
    }

    /// Returns the symmetric accepted flux
    /// `min(exp(-U(x)/T) q(y|x), exp(-U(y)/T) q(x|y))`.
    ///
    /// If `0 < Z = integral exp(-U(x)/T) dx < infinity`, dividing by `Z` gives
    /// detailed balance for the probability density `exp(-U/T)/Z`. The
    /// remaining probability stays at `x` and balances on the diagonal. No
    /// normalizability, convergence rate, or continuous diffusion invariance is
    /// established by this algebraic construction.
    pub fn unnormalized_accepted_flux(&self) -> Expr {
        let (forward, reverse) = self.log_joint_weights();
        exp(Expr::add([
            self.log_normalizer.clone(),
            minimum(forward, reverse),
        ]))
    }

    fn log_joint_weights(&self) -> (Expr, Expr) {
        (
            Expr::add([
                self.from_log_target.clone(),
                self.forward_log_weight.clone(),
            ]),
            Expr::add([self.to_log_target.clone(), self.reverse_log_weight.clone()]),
        )
    }
}

impl OuUlaStationarity {
    /// Solves the exact stationary variance of ULA on `U(x) = k (x-m)^2 / 2`.
    /// The mean remains `m`. The centered recursion has coefficient `1-kh`
    /// and innovation variance `2Th`, so `v = (1-kh)^2 v + 2Th`.
    ///
    /// # Errors
    /// Requires strictly positive rational `k`, `T`, and `h`, and `kh < 2`.
    pub fn new(
        curvature: BigRational,
        temperature: BigRational,
        step: BigRational,
    ) -> Result<Self, LangevinError> {
        let curvature = positive_rational(curvature, "curvature")?;
        let temperature = positive_rational(temperature, "temperature")?;
        let step = positive_rational(step, "step")?;
        let two = BigRational::from_integer(2.into());
        let stability_gap = &two - &curvature * step;
        if !stability_gap.is_positive() {
            return Err(LangevinError::UnstableOuStep);
        }
        let target_variance = temperature / curvature;
        let stationary_variance = &target_variance * two / stability_gap;
        Ok(Self {
            target_variance,
            stationary_variance,
        })
    }

    /// The continuous Gibbs variance `T/k`.
    pub fn target_variance(&self) -> &BigRational {
        &self.target_variance
    }

    /// The ULA invariant variance `T / (k (1-kh/2))`.
    pub fn stationary_variance(&self) -> &BigRational {
        &self.stationary_variance
    }

    /// The positive additive variance bias `Th/(2-kh)`.
    pub fn variance_bias(&self) -> BigRational {
        &self.stationary_variance - &self.target_variance
    }
}

fn positive_rational(
    value: BigRational,
    parameter: &'static str,
) -> Result<BigRational, LangevinError> {
    if value.denom().is_zero() {
        return Err(LangevinError::NonPositiveParameter(parameter));
    }
    let (numerator, denominator) = value.into_raw();
    let normalized = BigRational::new(numerator, denominator);
    if !normalized.is_positive() {
        return Err(LangevinError::NonPositiveParameter(parameter));
    }
    Ok(normalized)
}

fn minimum(left: Expr, right: Expr) -> Expr {
    // The ordering is structural, not numerical; it gives both directions the same abs operand.
    let (left, right) = if left <= right {
        (left, right)
    } else {
        (right, left)
    };
    let difference = &left - &right;
    let magnitude = match difference.as_rational() {
        Some(value) => Expr::from_normalized_rational(value.abs())
            .with_conditions(difference.domain_conditions().iter().cloned()),
        None => abs(difference),
    };
    let half = Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()));
    half * (left + right - magnitude)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::{DomainCondition, expand, simplify_elementary};

    #[test]
    fn continuous_langevin_generator_and_forward_residual_match_polynomial_identities() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let time = Expr::symbol("t");
        let potential = frac(1, 4) * x.pow_i64(4).unwrap() + &x * &y + &y * &y;
        let model = OverdampedLangevin::new(
            vec![Symbol::new("x"), Symbol::new("y")],
            Symbol::new("t"),
            potential,
            rational(3, 2),
        )
        .unwrap();
        let diffusion = model.diffusion();
        let covariance = diffusion.covariance().unwrap();
        assert_polynomial(covariance.entry(0, 0).unwrap(), Expr::integer(3));
        assert_eq!(covariance.entry(0, 1).unwrap(), Expr::integer(0));
        assert_polynomial(covariance.entry(1, 1).unwrap(), Expr::integer(3));

        let potential_x = x.pow_i64(3).unwrap() + &y;
        let potential_y = &x + 2 * &y;
        let observable = &x * &y + &x * &x;
        let generator = diffusion.infinitesimal_generator(&observable).unwrap();
        let expected_generator =
            Expr::integer(3) - &potential_x * (&y + 2 * &x) - &potential_y * &x;
        assert_polynomial(generator, expected_generator);

        let candidate = time + &x * &x + &y;
        let residual = diffusion
            .fokker_planck()
            .unwrap()
            .residual(&candidate)
            .unwrap();
        let forward = (3 * &x * &x + 2) * candidate + 2 * &x * &potential_x + &potential_y + 3;
        assert_polynomial(residual, Expr::integer(1) - forward);
    }

    #[test]
    fn mala_reverses_asymmetric_quartic_proposals_and_balances_accepted_flux() {
        let model = quartic_model();
        let x = [Expr::integer(1)];
        let y = [Expr::integer(2)];
        let step = rational(1, 2);
        let xy = model.mala_transition(&x, &y, step.clone()).unwrap();
        let yx = model.mala_transition(&y, &x, step).unwrap();

        let normalization = frac(-1, 2) * ln(4 * pi());
        let (proposal_xy, proposal_yx) = xy.proposal_log_densities();
        assert_eq!(proposal_xy, &normalization - frac(9, 16));
        assert_eq!(proposal_yx, &normalization - frac(9, 4));
        assert_eq!(
            yx.proposal_log_densities(),
            (proposal_yx.clone(), proposal_xy.clone())
        );
        assert_eq!(xy.log_hastings_ratio(), frac(-57, 16));
        assert_eq!(yx.log_hastings_ratio(), frac(57, 16));
        assert_eq!(xy.log_acceptance(), frac(-57, 16));
        assert_eq!(yx.log_acceptance(), Expr::integer(0));
        assert_eq!(xy.rejection_probability(), 1 - exp(frac(-57, 16)));
        assert_eq!(
            simplify_elementary(&yx.rejection_probability()).unwrap(),
            Expr::integer(0)
        );

        let weighted_xy = exp(frac(-1, 8) + proposal_xy + xy.log_acceptance());
        let weighted_yx = exp(Expr::integer(-2) + proposal_yx + yx.log_acceptance());
        assert_eq!(weighted_xy, exp(normalization - frac(17, 4)));
        assert_eq!(weighted_xy, weighted_yx);
        assert_eq!(xy.unnormalized_accepted_flux(), weighted_xy);
        assert_eq!(yx.unnormalized_accepted_flux(), weighted_yx);
    }

    #[test]
    fn mala_symbolic_reversal_shares_the_accepted_flux() {
        let model = quartic_model();
        let x = [Expr::symbol("x")];
        let y = [Expr::symbol("y")];
        let xy = model.mala_transition(&x, &y, rational(1, 3)).unwrap();
        let yx = model.mala_transition(&y, &x, rational(1, 3)).unwrap();

        assert_ne!(xy.proposal_log_densities().0, yx.proposal_log_densities().0);
        assert_polynomial(xy.log_hastings_ratio(), -yx.log_hastings_ratio());
        assert_eq!(
            xy.unnormalized_accepted_flux(),
            yx.unnormalized_accepted_flux()
        );
    }

    #[test]
    fn scalar_ou_ula_has_a_biased_exact_invariant_variance() {
        let curvature = rational(3, 1);
        let temperature = rational(5, 2);
        let step = rational(1, 2);
        let law =
            OuUlaStationarity::new(curvature.clone(), temperature.clone(), step.clone()).unwrap();
        assert_eq!(law.target_variance(), &rational(5, 6));
        assert_eq!(law.stationary_variance(), &rational(10, 3));
        assert_eq!(law.variance_bias(), rational(5, 2));

        let ar = rational(1, 1) - curvature * &step;
        assert_eq!(
            ar.pow(2) * law.stationary_variance() + rational(2, 1) * temperature * step,
            *law.stationary_variance(),
        );
    }

    #[test]
    fn scalar_ou_rejects_both_stability_endpoints_and_larger_steps() {
        let law_at_step = |step| OuUlaStationarity::new(rational(3, 1), rational(1, 1), step);
        assert_eq!(
            law_at_step(rational(0, 1)),
            Err(LangevinError::NonPositiveParameter("step"))
        );
        assert_eq!(
            law_at_step(rational(2, 3)),
            Err(LangevinError::UnstableOuStep)
        );
        assert_eq!(
            law_at_step(rational(3, 4)),
            Err(LangevinError::UnstableOuStep)
        );
        assert_eq!(
            OuUlaStationarity::new(rational(-1, 1), rational(1, 1), rational(1, 1)),
            Err(LangevinError::NonPositiveParameter("curvature")),
        );
    }

    #[test]
    fn construction_rejects_time_dependent_guards_and_invalid_temperature() {
        let time = Symbol::new("t");
        let model_for = |potential, temperature| {
            OverdampedLangevin::new(vec![Symbol::new("x")], time.clone(), potential, temperature)
        };
        let time_guarded = Expr::integer(1)
            .with_domain_condition(DomainCondition::NonZero(Expr::symbol(time.name())));
        assert_eq!(
            model_for(time_guarded, rational(1, 1)).unwrap_err(),
            LangevinError::TimeDependentPotential,
        );
        assert_eq!(
            model_for(Expr::integer(0), BigRational::new_raw(1.into(), 0.into())).unwrap_err(),
            LangevinError::NonPositiveParameter("temperature"),
        );
        assert_eq!(
            model_for(
                Expr::integer(0),
                BigRational::new_raw(1.into(), (-2).into())
            )
            .unwrap_err(),
            LangevinError::NonPositiveParameter("temperature"),
        );
        assert_eq!(
            OverdampedLangevin::new(vec![time.clone()], time, Expr::integer(0), rational(1, 1))
                .unwrap_err(),
            LangevinError::Sde(SdeError::InvalidCoordinates),
        );
    }

    #[test]
    fn transition_rejects_incorrect_endpoint_dimension_and_nonpositive_step() {
        let model = quartic_model();
        let point = [Expr::integer(1)];
        assert_eq!(
            model
                .mala_transition(&point, &[], rational(1, 2))
                .unwrap_err(),
            LangevinError::EndpointShape {
                expected: 1,
                from: 1,
                to: 0
            },
        );
        assert_eq!(
            model
                .mala_transition(&point, &point, rational(-1, 2))
                .unwrap_err(),
            LangevinError::NonPositiveParameter("step"),
        );
    }

    fn quartic_model() -> OverdampedLangevin {
        OverdampedLangevin::new(
            vec![Symbol::new("x")],
            Symbol::new("t"),
            frac(1, 4) * Expr::symbol("x").pow_i64(4).unwrap(),
            rational(2, 1),
        )
        .unwrap()
    }

    fn assert_polynomial(actual: Expr, expected: Expr) {
        assert_eq!(
            expand(&(&actual - &expected)).unwrap(),
            Expr::integer(0),
            "{actual} != {expected}"
        );
    }

    fn frac(num: i64, den: i64) -> Expr {
        Expr::rational(num, den).unwrap()
    }

    fn rational(num: i64, den: i64) -> BigRational {
        BigRational::new(num.into(), den.into())
    }
}
