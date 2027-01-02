//! Itô path weights and classical equilibrium response identities.

use symrs::math::{
    DifferentiationError, PredicateDecision, REAL_POSITIVE_DOMAIN_PREDICATE, exact_equal,
    is_exact_positive,
};
use symrs::{DomainCondition, Expr, Symbol, differentiate, simplify_full};
use symrs_sde::{SdeError, SdeSystem};
use thiserror::Error;

/// Failure to construct a path weight or evaluate a response identity.
#[derive(Clone, Debug, Eq, PartialEq, Error)]
#[non_exhaustive]
pub enum ResponseError {
    #[error("the velocity and response vectors have different lengths ({velocities} and {fields})")]
    FieldShape { velocities: usize, fields: usize },
    #[error("thermal energy must be strictly positive")]
    NonPositiveThermalEnergy,
    #[error("equilibrium thermal energy must be independent of the lag")]
    LagDependentThermalEnergy,
    #[error(transparent)]
    Sde(#[from] SdeError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
}

/// Result of testing the positive-lag fluctuation–dissipation identity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FdtCheck {
    residual: Expr,
    decision: PredicateDecision,
}

impl FdtCheck {
    /// The simplified residual `k_B T * R(τ) + dC(τ)/dτ`, with its domain restrictions.
    #[must_use]
    pub fn residual(&self) -> &Expr {
        &self.residual
    }

    /// Whether the residual is exactly zero on its stated domain.
    /// `Unknown` means the symbolic check did not establish equality or inequality.
    #[must_use]
    pub fn decision(&self) -> PredicateDecision {
        self.decision
    }
}

/// Evaluates the bulk Martin–Siggia–Rose–Janssen–De Dominicis action density.
///
/// The SDE is put in Itô form `dx = a dt + B dW`, with independent standard
/// Brownian increments `E[dW_k dW_l] = δ_kl dt`. For `Q = B Bᵀ`, this returns
/// `pᵀ(v - a) - pᵀ Q p / 2`, in the `exp(-S)` convention with each response
/// field `p` integrated along an imaginary contour. Averaging the Fourier
/// constraint over each prepoint Gaussian increment gives the quadratic term
/// without an extra drift Jacobian or an inverse of `Q`.
///
/// Both input slices are in SDE state order. For the formal path integral,
/// `v` denotes the path velocity and `p` is independent of the model coordinates.
/// The returned density can also be evaluated at arbitrary expressions. The
/// initial law and endpoint terms are not part of this bulk density.
///
/// # Errors
/// Returns an error if either slice has the wrong length or the SDE local
/// Laplace symbol cannot be evaluated.
pub fn msrjd_integrand(
    system: &SdeSystem,
    velocities: &[Expr],
    response_fields: &[Expr],
) -> Result<Expr, ResponseError> {
    if velocities.len() != response_fields.len() {
        return Err(ResponseError::FieldShape {
            velocities: velocities.len(),
            fields: response_fields.len(),
        });
    }

    let symbol = system.local_laplace_symbol(response_fields)?;
    let kinetic = velocities
        .iter()
        .zip(response_fields)
        .map(|(velocity, response)| Expr::mul([velocity.clone(), response.clone()]));
    Ok(Expr::add(
        kinetic.chain([Expr::mul([Expr::integer(-1), symbol])]),
    ))
}

/// Checks `k_B T * R_AB(τ) = -dC_AB(τ)/dτ` at strictly positive lag.
///
/// Supply the equilibrium connected correlation `C_AB(τ) = ⟨A(s+τ)B(s)⟩_c`
/// and the causal response of `A(s+τ)` to `h(s)` with the perturbing energy
/// `-h(s)B`. Use their positive-lag branches, not a step or delta function at
/// the origin. The test is conditional on the supplied functions’ domains and
/// does not establish equilibrium, causality, or equal-time behavior.
///
/// # Errors
/// Returns an error if the thermal energy is provably nonpositive or depends
/// on the lag, or if the correlation cannot be symbolically differentiated.
pub fn check_equilibrium_fdt(
    lag: &Symbol,
    thermal_energy: &Expr,
    response: &Expr,
    correlation: &Expr,
) -> Result<FdtCheck, ResponseError> {
    if thermal_energy.contains_symbol(lag) {
        return Err(ResponseError::LagDependentThermalEnergy);
    }
    let energy_sign = is_exact_positive(thermal_energy);
    if thermal_energy.is_zero() || energy_sign == PredicateDecision::False {
        return Err(ResponseError::NonPositiveThermalEnergy);
    }

    let slope = differentiate(correlation, lag)?;
    let residual = simplify_full(
        &Expr::add([Expr::mul([thermal_energy.clone(), response.clone()]), slope]),
        None,
    )
    .with_domain_condition(positive_domain(Expr::symbol(lag.name())));
    let residual = if energy_sign == PredicateDecision::Unknown {
        residual.with_domain_condition(positive_domain(thermal_energy.clone()))
    } else {
        residual
    };
    let zero = Expr::integer(0).with_conditions(residual.domain_conditions().iter().cloned());
    let decision = exact_equal(&residual, &zero);
    Ok(FdtCheck { residual, decision })
}

fn positive_domain(value: Expr) -> DomainCondition {
    DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [value])
}

#[cfg(test)]
mod tests {
    use symrs::math::{PredicateDecision, exact_equal};
    use symrs::{DomainCondition, Expr, Symbol, SymbolicExprMatrix};
    use symrs_sde::{SdeConvention, SdeSystem};

    use super::{ResponseError, check_equilibrium_fdt, msrjd_integrand};

    #[test]
    fn scalar_ou_action_uses_standard_brownian_normalization() {
        let x = Expr::symbol("x");
        let v = Expr::symbol("v");
        let p = Expr::symbol("p");
        let system = SdeSystem::scalar(
            Symbol::new("x"),
            Symbol::new("t"),
            SdeConvention::Ito,
            times(-6, x.clone()),
            Expr::integer(3),
        )
        .unwrap();
        let action =
            msrjd_integrand(&system, std::slice::from_ref(&v), std::slice::from_ref(&p)).unwrap();
        let expected = Expr::add([
            Expr::mul([p.clone(), Expr::add([v, times(6, x)])]),
            Expr::mul([Expr::rational(-9, 2).unwrap(), square(p)]),
        ]);
        assert_eq!(exact_equal(&action, &expected), PredicateDecision::True);
    }

    #[test]
    fn rank_one_two_state_noise_retains_both_cross_terms() {
        let [p, q, v, w] = ["p", "q", "v", "w"].map(Expr::symbol);
        let noise =
            SymbolicExprMatrix::from_rows(vec![vec![Expr::integer(1)], vec![Expr::integer(2)]])
                .unwrap();
        let system = SdeSystem::new(
            vec![Symbol::new("x"), Symbol::new("y")],
            Symbol::new("t"),
            SdeConvention::Ito,
            vec![Expr::integer(0), Expr::integer(0)],
            noise,
        )
        .unwrap();
        let action =
            msrjd_integrand(&system, &[v.clone(), w.clone()], &[p.clone(), q.clone()]).unwrap();
        let expected = Expr::add([
            Expr::mul([p.clone(), v]),
            Expr::mul([q.clone(), w]),
            Expr::mul([Expr::integer(-2), p.clone(), q.clone()]),
            Expr::mul([Expr::rational(-1, 2).unwrap(), square(p)]),
            times(-2, square(q)),
        ]);
        assert_eq!(exact_equal(&action, &expected), PredicateDecision::True);
    }

    #[test]
    fn multiplicative_stratonovich_noise_shifts_the_prepoint_drift() {
        let [x, v, p] = ["x", "v", "p"].map(Expr::symbol);
        let system = SdeSystem::scalar(
            Symbol::new("x"),
            Symbol::new("t"),
            SdeConvention::Stratonovich,
            times(-1, x.clone()),
            times(2, x.clone()),
        )
        .unwrap();
        let action =
            msrjd_integrand(&system, std::slice::from_ref(&v), std::slice::from_ref(&p)).unwrap();
        let expected = Expr::add([
            Expr::mul([p.clone(), Expr::add([v, times(-1, x.clone())])]),
            Expr::mul([Expr::integer(-2), square(x), square(p)]),
        ]);
        assert_eq!(exact_equal(&action, &expected), PredicateDecision::True);
    }

    #[test]
    fn deterministic_action_accepts_evaluated_fields_and_checks_shape() {
        let system = SdeSystem::new(
            vec![Symbol::new("x")],
            Symbol::new("t"),
            SdeConvention::Ito,
            vec![Expr::integer(1)],
            SymbolicExprMatrix::zeros(1, 0).unwrap(),
        )
        .unwrap();
        let value = [Expr::integer(2)];
        assert_eq!(msrjd_integrand(&system, &value, &value).unwrap(), value[0]);
        assert_eq!(
            msrjd_integrand(&system, &[], &value),
            Err(ResponseError::FieldShape {
                velocities: 0,
                fields: 1
            }),
        );
        assert!(matches!(
            msrjd_integrand(&system, &[], &[]),
            Err(ResponseError::Sde(_)),
        ));
    }

    #[test]
    fn covariance_domain_survives_even_when_the_noise_term_vanishes() {
        let guard = DomainCondition::NonZero(Expr::symbol("x"));
        let system = SdeSystem::scalar(
            Symbol::new("x"),
            Symbol::new("t"),
            SdeConvention::Ito,
            Expr::integer(0),
            Expr::integer(0).with_domain_condition(guard.clone()),
        )
        .unwrap();
        let action = msrjd_integrand(&system, &[Expr::integer(0)], &[Expr::integer(0)]).unwrap();
        assert_eq!(action, Expr::integer(0).with_domain_condition(guard));
    }

    #[test]
    fn equilibrium_fdt_checks_the_ou_response_to_a_conjugate_field() {
        let lag = Symbol::new("tau");
        let decay = Expr::apply("exp", [times(-6, Expr::symbol("tau"))]);
        // Mobility 3, stiffness 2, k_B T = 3/2: relaxation rate 6 and variance 3/4.
        let correlation = Expr::mul([Expr::rational(3, 4).unwrap(), decay.clone()]);
        let response = times(3, decay);
        let thermal_energy = Expr::rational(3, 2).unwrap();
        let check = check_equilibrium_fdt(&lag, &thermal_energy, &response, &correlation).unwrap();
        assert_eq!(check.decision(), PredicateDecision::True);
        assert!(check.residual().is_zero());

        let wrong_sign = times(-1, response);
        let check =
            check_equilibrium_fdt(&lag, &thermal_energy, &wrong_sign, &correlation).unwrap();
        assert_eq!(check.decision(), PredicateDecision::False);
    }

    #[test]
    fn fdt_is_conditional_on_positive_lag_energy_and_input_domain() {
        let lag = Symbol::new("tau");
        let lag_expr = Expr::symbol("tau");
        let thermal_energy = Expr::symbol("kT");
        let input_guard =
            DomainCondition::NonZero(Expr::add([lag_expr.clone(), Expr::integer(-3)]));
        let correlation = Expr::mul([thermal_energy.clone(), times(-1, lag_expr.clone())])
            .with_domain_condition(input_guard.clone());
        let check =
            check_equilibrium_fdt(&lag, &thermal_energy, &Expr::integer(1), &correlation).unwrap();
        let positive = |value| {
            DomainCondition::predicate(symrs::math::REAL_POSITIVE_DOMAIN_PREDICATE, [value])
        };
        assert_eq!(check.decision(), PredicateDecision::True);
        assert_eq!(
            check.residual(),
            &Expr::integer(0).with_conditions([
                input_guard,
                positive(lag_expr),
                positive(thermal_energy)
            ]),
        );
    }

    #[test]
    fn fdt_does_not_decide_an_unknown_response_amplitude() {
        let check = check_equilibrium_fdt(
            &Symbol::new("tau"),
            &Expr::integer(1),
            &Expr::symbol("amplitude"),
            &times(-1, Expr::symbol("tau")),
        )
        .unwrap();
        assert_eq!(check.decision(), PredicateDecision::Unknown);
        assert!(!check.residual().is_zero());
    }

    #[test]
    fn fdt_rejects_nonphysical_energy_and_unsupported_differentiation() {
        let lag = Symbol::new("tau");
        let zero = Expr::integer(0);
        let one = Expr::integer(1);
        for energy in [Expr::integer(-1), zero.clone()] {
            assert_eq!(
                check_equilibrium_fdt(&lag, &energy, &zero, &zero),
                Err(ResponseError::NonPositiveThermalEnergy),
            );
        }
        let lag_expr = Expr::symbol("tau");
        assert_eq!(
            check_equilibrium_fdt(&lag, &lag_expr, &zero, &zero),
            Err(ResponseError::LagDependentThermalEnergy),
        );
        let opaque = Expr::apply("Opaque", [lag_expr]);
        assert!(matches!(
            check_equilibrium_fdt(&lag, &one, &zero, &opaque),
            Err(ResponseError::Differentiation(_)),
        ));
    }

    fn times(coefficient: i32, value: Expr) -> Expr {
        Expr::mul([Expr::integer(coefficient), value])
    }

    fn square(value: Expr) -> Expr {
        Expr::pow(value, 2).unwrap()
    }
}
