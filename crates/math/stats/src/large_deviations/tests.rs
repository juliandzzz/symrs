use std::collections::BTreeMap;

use num_traits::ToPrimitive;
use symrs::math::BinaryPrecision;
use symrs::{PiecewiseEvaluation, Predicate, evaluate_real};

use super::*;
use crate::expressions::{add, int, is_zero, log, one, pow, rat};

#[test]
fn normal_rate_is_the_exact_quadratic_conjugate() {
    let law = Distribution::normal(int(2), int(3)).unwrap();
    let cgf = cgf(&law);
    assert_eq!(cgf.at(&zero()).unwrap().as_rational(), zero().as_rational());
    assert_eq!(rate(&cgf, int(5)).as_rational(), rat(3, 2).as_rational());
    assert!(is_zero(&rate(&cgf, int(2))));
}

#[test]
fn bernoulli_rate_is_binary_kl_and_preserves_support() {
    let law = Distribution::bernoulli(rat(1, 2)).unwrap();
    let cgf = cgf(&law);
    let x = 0.25_f64;
    let expected = x * (2.0 * x).ln() + (1.0 - x) * (2.0 * (1.0 - x)).ln();
    assert_close(&rate(&cgf, rat(1, 4)), expected);
    assert_close(&rate(&cgf, zero()), 2.0_f64.ln());
    assert_close(&rate(&cgf, one()), 2.0_f64.ln());
    assert_eq!(rate(&cgf, int(-1)), infinity());
    assert_eq!(rate(&cgf, int(2)), infinity());
    assert_eq!(
        cgf.cramer_rate(&Expr::symbol("x"))
            .unwrap()
            .branches()
            .len(),
        4
    );
}

#[test]
fn poisson_rate_has_finite_left_endpoint_and_infinite_negative_branch() {
    let law = Distribution::poisson(int(2)).unwrap();
    let cgf = cgf(&law);
    assert_close(&rate(&cgf, int(3)), 3.0 * 1.5_f64.ln() - 1.0);
    assert_eq!(rate(&cgf, zero()), int(2));
    assert_eq!(rate(&cgf, int(-1)), infinity());
}

#[test]
fn exponential_rate_checks_convergence_and_nonattainable_support_boundary() {
    let cgf = cgf(&Distribution::exponential(int(2)).unwrap());
    assert_close(&rate(&cgf, one()), 1.0 - 2.0_f64.ln());
    assert_eq!(rate(&cgf, zero()), infinity());
    assert_eq!(rate(&cgf, int(-1)), infinity());
    assert!(matches!(
        cgf.at(&int(2)),
        Err(LargeDeviationError::OutsideTiltDomain)
    ));
    assert!(matches!(
        cgf.at(&int(3)),
        Err(LargeDeviationError::OutsideTiltDomain)
    ));
}

#[test]
fn additional_families_use_their_own_parameterizations() {
    let binomial = cgf(&Distribution::binomial(4, rat(1, 2)).unwrap());
    assert_close(&rate(&binomial, one()), 0.5_f64.ln() + 3.0 * 1.5_f64.ln());
    let gamma = cgf(&Distribution::gamma(int(2), int(3)).unwrap());
    let chi_squared = cgf(&Distribution::chi_squared(int(4)).unwrap());
    assert!(is_zero(&rate(&gamma, rat(2, 3))));
    assert!(is_zero(&rate(&chi_squared, int(4))));
    let geometric = cgf(&Distribution::geometric(rat(1, 2)).unwrap());
    assert_close(
        &rate(&geometric, int(3)),
        (2.0_f64 / 3.0).ln() + 2.0 * (4.0_f64 / 3.0).ln(),
    );
    assert_close(&rate(&geometric, one()), 2.0_f64.ln());
    assert_eq!(rate(&geometric, zero()), infinity());
    assert!(matches!(
        geometric.at(&log(int(2))),
        Err(LargeDeviationError::OutsideTiltDomain)
    ));
}

#[test]
fn point_masses_have_finite_rate_only_at_the_atom() {
    for (law, point) in [
        (Distribution::bernoulli(one()).unwrap(), 1),
        (Distribution::poisson(zero()).unwrap(), 0),
        (Distribution::binomial(4, one()).unwrap(), 4),
        (Distribution::geometric(one()).unwrap(), 1),
    ] {
        let cgf = cgf(&law);
        assert!(is_zero(&rate(&cgf, int(point))));
        assert_eq!(rate(&cgf, int(point + 1)), infinity());
    }
}

#[test]
fn distribution_guards_and_symbolic_rate_branches_do_not_assume_nondegeneracy() {
    let p = Expr::symbol("p");
    let law = Distribution::bernoulli(p.clone()).unwrap();
    let cgf = cgf(&law);
    assert!(cgf.expression().domain_conditions().iter().any(|guard| matches!(guard, DomainCondition::Predicate { name, .. } if name.as_ref() == "symrs::systems::unit_probability")));
    let rate = cgf.cramer_rate(&rat(1, 2)).unwrap();
    assert_eq!(rate.branches().len(), 2);
    let mut assumptions = Assumptions::new();
    assumptions
        .assume(Predicate::equal(p, one()), true)
        .unwrap();
    assert!(
        matches!(rate.evaluate(&assumptions), PiecewiseEvaluation::Selected { value, .. } if value.without_conditions() == infinity())
    );
    assert!(matches!(
        CumulantGeneratingFunction::from_distribution(&law, Symbol::new("p")),
        Err(LargeDeviationError::TiltCollision)
    ));
    assert!(matches!(
        CumulantGeneratingFunction::from_distribution(
            &Distribution::cauchy(zero(), one()).unwrap(),
            Symbol::new("t")
        ),
        Err(LargeDeviationError::UnsupportedDistribution("Cauchy"))
    ));
}

#[test]
fn supplied_scaled_cgf_uses_cas_and_does_not_invent_boundary_values() {
    let t = Expr::symbol("t");
    let symbol = Symbol::new("t");
    let cgf = CumulantGeneratingFunction::from_expr(pow(t.clone(), 2), symbol.clone(), None, None)
        .unwrap();
    assert_eq!(
        gartner_ellis_rate(&cgf, &int(4))
            .unwrap()
            .default()
            .unwrap()
            .as_rational(),
        int(4).as_rational()
    );
    assert!(matches!(
        CumulantGeneratingFunction::from_expr(
            add([one(), pow(t.clone(), 2)]),
            symbol.clone(),
            None,
            None
        ),
        Err(LargeDeviationError::NotNormalized)
    ));
    let restricted =
        CumulantGeneratingFunction::from_expr(pow(t, 2), symbol, Some(int(-1)), Some(one()))
            .unwrap();
    assert!(matches!(
        restricted.at(&one()),
        Err(LargeDeviationError::OutsideTiltDomain)
    ));
    assert!(matches!(
        restricted.cramer_rate(&int(4)),
        Err(LargeDeviationError::NoInteriorSaddle)
    ));
}

#[test]
fn supplied_exponential_cgf_uses_a_transcendental_saddle() {
    let t = Expr::symbol("t");
    let expression = sub(crate::expressions::exp(t), one());
    let cgf =
        CumulantGeneratingFunction::from_expr(expression, Symbol::new("t"), None, None).unwrap();
    assert_close(&rate(&cgf, int(2)), 2.0 * 2.0_f64.ln() - 1.0);
}

#[test]
fn markov_occupation_tilts_give_the_dominant_eigenvalue() {
    let tilt = Symbol::new("t");
    let ct = ctmc_occupation_cgf(tilt.clone(), [int(2), int(3)], [zero(), one()]).unwrap();
    assert!(is_zero(&ct.at(&zero()).unwrap()));
    assert_eq!(ct.at(&int(2)).unwrap().as_rational(), one().as_rational());
    let dt = dtmc_occupation_cgf(tilt.clone(), [one(), one()], [zero(), one()]).unwrap();
    assert_close(&dt.at(&log(int(4))).unwrap(), 2.0_f64.ln());
    assert!(ctmc_occupation_cgf(tilt.clone(), [zero(), one()], [zero(), one()]).is_err());
    assert!(dtmc_occupation_cgf(tilt, [int(2), one()], [zero(), one()]).is_err());
}

#[test]
fn sanov_rate_validates_simplexes_and_respects_boundary_conventions() {
    assert_eq!(
        sanov_rate(&[one(), zero()], &[one(), zero()]).unwrap(),
        zero()
    );
    assert_eq!(
        sanov_rate(&[zero(), one()], &[one(), zero()]).unwrap(),
        infinity()
    );
    assert_eq!(
        sanov_rate(&[one(), zero()], &[rat(1, 2), rat(1, 2)]).unwrap(),
        log(int(2))
    );
    assert!(matches!(
        sanov_rate(&[], &[]),
        Err(LargeDeviationError::AlphabetSize)
    ));
    assert!(sanov_rate(&[one(), one()], &[one(), zero()]).is_err());
    let p = Expr::symbol("p");
    let q = Expr::symbol("q");
    let result = sanov_rate(&[one(), zero()], &[p, q]).unwrap();
    assert!(result.domain_conditions().iter().any(|guard| matches!(guard, DomainCondition::Predicate { name, .. } if name.as_ref() == "algebra.equal")));
}

fn cgf(law: &Distribution) -> CumulantGeneratingFunction {
    CumulantGeneratingFunction::from_distribution(law, Symbol::new("t")).unwrap()
}

fn rate(cgf: &CumulantGeneratingFunction, x: Expr) -> Expr {
    let rate = cgf.cramer_rate(&x).unwrap();
    assert!(rate.branches().is_empty());
    rate.default().unwrap().clone()
}

fn assert_close(value: &Expr, expected: f64) {
    let approximation = evaluate_real(
        &value.without_conditions(),
        &BTreeMap::new(),
        BinaryPrecision::new(64).unwrap(),
    )
    .unwrap();
    let actual = approximation.to_rational().to_f64().unwrap();
    assert!(
        (actual - expected).abs() < 1e-12,
        "{value}: {actual} != {expected}"
    );
}
