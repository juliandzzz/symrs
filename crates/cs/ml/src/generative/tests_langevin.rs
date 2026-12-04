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
    let expected_generator = Expr::integer(3) - &potential_x * (&y + 2 * &x) - &potential_y * &x;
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
    let law = OuUlaStationarity::new(curvature.clone(), temperature.clone(), step.clone()).unwrap();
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
    let time_guarded =
        Expr::integer(1).with_domain_condition(DomainCondition::NonZero(Expr::symbol(time.name())));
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
