use std::collections::BTreeMap;
use std::num::NonZeroU64;

use num_traits::ToPrimitive;
use symrs::math::{BinaryPrecision, log_gamma};
use symrs::{Predicate, evaluate_real};

use super::glm::GlmFamily;
use super::*;
use crate::Distribution;
use crate::expressions::{div, i, log, one, pi, positive, pow, rat};

#[test]
fn normal_score_and_observed_information_use_the_supplied_data() {
    let x = Symbol::new("x");
    let parameters = [Symbol::new("m"), Symbol::new("v")];
    let density = normal_log_density(&x, &parameters);
    let likelihood = log_likelihood(&density, &x, &[one(), int(3)]).unwrap();
    let gradient = score(&likelihood, &parameters).unwrap();
    let information = observed_fisher_information(&likelihood, &parameters).unwrap();
    let at = |matrix: &SymbolicExprMatrix, row, column| {
        matrix
            .entry(row, column)
            .unwrap()
            .subs([(&parameters[0], int(2)), (&parameters[1], int(3))])
            .unwrap()
    };

    assert_rational(&at(&gradient, 0, 0), 0, 1);
    assert_rational(&at(&gradient, 1, 0), -2, 9);
    assert_rational(&at(&information, 0, 0), 2, 3);
    assert_rational(&at(&information, 0, 1), 0, 1);
    assert_rational(&at(&information, 1, 0), 0, 1);
    assert_rational(&at(&information, 1, 1), -1, 27);
}

#[test]
fn expected_information_uses_model_moments_and_scales_cramer_rao_bound() {
    let x = Symbol::new("x");
    let parameters = [Symbol::new("m"), Symbol::new("v")];
    let density = normal_log_density(&x, &parameters);
    let law = Distribution::normal(Expr::from(&parameters[0]), Expr::from(&parameters[1])).unwrap();
    let mean = law.mean().unwrap();
    let variance = law.variance().unwrap();
    let expected = expected_fisher_information(&density, &x, &parameters, 3, |value| {
        // Normal observed information is at most quadratic in x. Its exact
        // expectation uses the centered Taylor terms of orders 0 and 2.
        let at_mean = |expr: &Expr| expr.subs([(&x, &mean)]);
        let second = value.diff(&x).unwrap().diff(&x).unwrap();
        Ok(add([
            at_mean(value)?,
            mul([rat(1, 2), variance.clone(), at_mean(&second)?]),
        ]))
    })
    .unwrap();
    let single = law.fisher_information().unwrap();
    let at = |expr: Expr| {
        expr.subs([(&parameters[0], int(2)), (&parameters[1], int(3))])
            .unwrap()
    };
    let bound = cramer_rao_bound(&expected).unwrap();
    let identity = expected.mul(&bound).unwrap();
    for row in 0..2 {
        for column in 0..2 {
            assert_eq!(
                at(expected.entry(row, column).unwrap()).as_rational(),
                at(mul([int(3), single.entry(row, column).unwrap()])).as_rational(),
            );
            assert_rational(
                &at(identity.entry(row, column).unwrap()),
                i64::from(row == column),
                1,
            );
        }
    }
    assert!(!expected.domain_conditions().is_empty());
    assert_rational(&at(bound.entry(0, 0).unwrap()), 1, 1);
    assert_rational(&at(bound.entry(1, 1).unwrap()), 6, 1);
    assert_rational(&at(bound.entry(0, 1).unwrap()), 0, 1);
    assert!(matches!(
        expected_fisher_information(&density, &x, &parameters, 1, |entry| Ok(entry.clone())),
        Err(InferenceError::UnboundObservation(_))
    ));
}

#[test]
fn generic_score_solving_keeps_domain_validity_without_certifying_maxima() {
    let theta = Symbol::new("theta");
    let t = Expr::from(&theta);
    let parameters = std::slice::from_ref(&theta);
    let square = pow(t.clone(), 2);
    let SolveSet::Finite { roots, .. } =
        solve_score_equations(&square, parameters, &Assumptions::new()).unwrap()
    else {
        panic!("expected a stationary point at the minimum");
    };
    assert_eq!(roots.len(), 1);
    assert!(roots[0].coordinates()[0].is_zero());

    let restricted = square.with_domain_condition(DomainCondition::NonZero(t.clone()));
    assert!(matches!(
        solve_score_equations(&restricted, parameters, &Assumptions::new()).unwrap(),
        SolveSet::Empty
    ));
    assert!(matches!(
        solve_score_equations(&Expr::apply("sin", [t]), parameters, &Assumptions::new()).unwrap(),
        SolveSet::Unsupported(_)
    ));
}

#[test]
fn invalid_sample_or_domain_is_rejected_before_derivatives() {
    let x = Symbol::new("x");
    let positive_log = log(Expr::from(&x));
    assert_eq!(
        log_likelihood(&positive_log, &x, &[]),
        Err(InferenceError::EmptySample)
    );
    assert!(log_likelihood(&positive_log, &x, &[i()]).is_err());
    assert!(matches!(
        log_likelihood(&positive_log, &x, &[zero()]),
        Err(InferenceError::DomainViolation(_))
    ));
    assert!(score(&one(), &[]).is_err());
    assert!(score(&one(), &[x.clone(), x.clone()]).is_err());
    assert_eq!(
        expected_fisher_information(&positive_log, &x, std::slice::from_ref(&x), 1, |expr| Ok(
            expr.clone()
        )),
        Err(InferenceError::ObservationIsParameter)
    );
}

#[test]
fn closed_family_mles_are_exact_and_handle_boundaries() {
    let normal = normal_mle(&[one(), int(3)]).unwrap();
    assert_eq!(normal, Distribution::normal(int(2), one()).unwrap());
    assert_eq!(
        poisson_mle(&[0, 2, 1]).unwrap(),
        Distribution::poisson(one()).unwrap()
    );
    assert_eq!(
        poisson_mle(&[0, 0]).unwrap(),
        Distribution::poisson(zero()).unwrap()
    );
    assert_eq!(
        exponential_mle(&[zero(), int(2)]).unwrap(),
        Distribution::exponential(one()).unwrap()
    );
    assert_eq!(
        bernoulli_mle(&[true, true, false]).unwrap(),
        Distribution::bernoulli(rat(2, 3)).unwrap()
    );
    assert_eq!(
        bernoulli_mle(&[true]).unwrap(),
        Distribution::bernoulli(one()).unwrap()
    );
    assert_eq!(
        gamma_rate_mle(&int(2), &[one(), int(3)]).unwrap(),
        Distribution::gamma(int(2), one()).unwrap()
    );

    assert!(matches!(
        normal_mle(&[one(), one()]),
        Err(InferenceError::NoFiniteMaximum(_))
    ));
    assert!(matches!(
        exponential_mle(&[zero()]),
        Err(InferenceError::NoFiniteMaximum(_))
    ));
    assert!(gamma_rate_mle(&one(), &[zero()]).is_err());
    assert!(exponential_mle(&[int(-1)]).is_err());
    assert_eq!(poisson_mle(&[]), Err(InferenceError::EmptySample));
}

#[test]
fn linear_regression_mle_uses_rss_over_n_and_requires_rank_and_positive_variance() {
    let design = [vec![one(), zero()], vec![one(), one()], vec![one(), int(2)]];
    let fit = linear_regression_mle(&design, &[one(), int(4), int(3)]).unwrap();
    assert_rational(&fit.coefficients().entry(0, 0).unwrap(), 5, 3);
    assert_rational(&fit.coefficients().entry(1, 0).unwrap(), 1, 1);
    assert_rational(fit.variance(), 8, 9);
    assert!(matches!(
        linear_regression_mle(&design, &[one(), int(2), int(3)]),
        Err(InferenceError::NoFiniteMaximum(_))
    ));
    let rank_deficient = [vec![one(), one()], vec![one(), one()], vec![one(), one()]];
    assert!(matches!(
        linear_regression_mle(&rank_deficient, &[one(), int(4), int(3)]),
        Err(InferenceError::Matrix(SymbolicMatrixError::Underdetermined))
    ));
}

#[test]
fn natural_normal_partition_derivatives_are_sufficient_moments() {
    let eta = [Symbol::new("eta1"), Symbol::new("eta2")];
    let law = Distribution::normal(int(2), one()).unwrap();
    let factor = sufficient_factorization(&law, &[one(), int(3)], &eta).unwrap();
    assert_eq!(factor.statistics(), &[int(4), int(10)]);
    let expected = add([int(-1), log(rat(1, 2)), neg(log(pi()))]);
    assert_formula(factor.log_likelihood().unwrap().expand().unwrap(), expected);
    assert_eq!(factor.natural_parameters(), &[int(2), rat(-1, 2)]);
    let (mean, covariance) = factor.log_partition_derivatives().unwrap();
    let at = |matrix: &SymbolicExprMatrix, row, column| {
        matrix
            .entry(row, column)
            .unwrap()
            .subs(eta.iter().zip(factor.natural_parameters()))
            .unwrap()
    };
    assert_rational(&at(&mean, 0, 0), 2, 1);
    assert_rational(&at(&mean, 1, 0), 5, 1);
    assert_rational(&at(&covariance, 0, 0), 1, 1);
    assert_rational(&at(&covariance, 0, 1), 4, 1);
    assert_rational(&at(&covariance, 1, 1), 18, 1);
}

#[test]
fn factorization_matches_gamma_exponential_and_discrete_log_likelihoods() {
    let eta = [Symbol::new("eta1"), Symbol::new("eta2")];
    let sample = [one(), int(2)];
    let exp = Distribution::exponential(int(2)).unwrap();
    let poisson = Distribution::poisson(int(2)).unwrap();
    let gamma = Distribution::gamma(int(2), int(3)).unwrap();
    let bernoulli = Distribution::bernoulli(rat(1, 4)).unwrap();
    for (law, expected) in [
        (&exp, 2.0 * 2.0_f64.ln() - 6.0),
        (&poisson, 2.0 * 2.0_f64.ln() - 4.0),
    ] {
        let factor = sufficient_factorization(law, &sample, &eta[..1]).unwrap();
        assert_numeric(&factor.log_likelihood().unwrap(), expected);
    }
    let factor = sufficient_factorization(&bernoulli, &[zero(), one()], &eta[..1]).unwrap();
    let bernoulli_likelihood = add([log(rat(1, 3)), mul([int(-2), log(rat(4, 3))])]);
    assert_formula(
        factor.log_likelihood().unwrap().simplify().unwrap(),
        bernoulli_likelihood,
    );
    let factor = sufficient_factorization(&gamma, &sample, &eta).unwrap();
    let gamma_likelihood = add([
        int(-9),
        log(int(2)),
        mul([int(4), log(int(3))]),
        mul([int(-2), log_gamma(int(2))]),
    ]);
    assert_formula(
        factor.log_likelihood().unwrap().expand().unwrap(),
        gamma_likelihood,
    );
    let (_, covariance) = factor.log_partition_derivatives().unwrap();
    let cross = covariance
        .entry(0, 1)
        .unwrap()
        .subs(eta.iter().zip(factor.natural_parameters()))
        .unwrap();
    assert_rational(&cross, 1, 3);
    assert!(sufficient_factorization(&poisson, &[rat(1, 2)], &eta[..1]).is_err());
    assert!(
        sufficient_factorization(
            &Distribution::bernoulli(zero()).unwrap(),
            &[zero()],
            &eta[..1]
        )
        .is_err()
    );
}

#[test]
fn canonical_glm_deviance_handles_saturated_counts_and_continuous_families() {
    let binomial = GlmFamily::Binomial(NonZeroU64::new(4).unwrap());
    assert_rational(
        &GlmFamily::Gaussian
            .deviance(&[one(), int(3)], &[zero(), int(5)])
            .unwrap(),
        5,
        1,
    );
    assert_rational(
        &GlmFamily::Poisson.deviance(&[zero()], &[int(3)]).unwrap(),
        6,
        1,
    );
    assert_numeric(
        &binomial
            .deviance(&[zero(), int(4)], &[one(), int(2)])
            .unwrap(),
        8.0 * ((4.0_f64 / 3.0).ln() + 2.0_f64.ln()),
    );
    assert_numeric(
        &GlmFamily::Gamma.deviance(&[int(2)], &[one()]).unwrap(),
        2.0 * (1.0 - 2.0_f64.ln()),
    );
    assert_rational(&GlmFamily::Gamma.canonical_link(&int(2)).unwrap(), -1, 2);
    assert_rational(&GlmFamily::Gamma.inverse_link(&rat(-1, 2)).unwrap(), 2, 1);
    assert_rational(&binomial.inverse_link(&zero()).unwrap(), 2, 1);
    assert!(GlmFamily::Gamma.inverse_link(&one()).is_err());
    assert!(GlmFamily::Poisson.deviance(&[rat(3, 2)], &[one()]).is_err());
    assert!(binomial.deviance(&[int(5)], &[one()]).is_err());
    assert!(binomial.deviance(&[int(4)], &[int(4)]).is_err());
}

#[test]
fn canonical_glm_weights_and_fisher_scoring_step_agree() {
    let mu = Expr::symbol("mu");
    let design = [vec![one()], vec![one()]];
    let fit = GlmFamily::Poisson
        .fisher_scoring(&design, &[int(3), zero()], &[mu.clone(), int(3)], &one())
        .unwrap();
    let at = |expr: &Expr| expr.subs([(&mu, int(2))]).unwrap();
    assert_rational(&at(&fit.weights()[0]), 2, 1);
    assert_rational(&at(&fit.score().entry(0, 0).unwrap()), -2, 1);
    assert_rational(&at(&fit.information().entry(0, 0).unwrap()), 5, 1);
    assert_rational(
        &at(&fit.coefficient_step().unwrap().entry(0, 0).unwrap()),
        -2,
        5,
    );
    assert_numeric(&at(&fit.working_response()[0]), 2.0_f64.ln() + 0.5);

    let binomial = GlmFamily::Binomial(NonZeroU64::new(4).unwrap());
    for (family, dispersion, expected) in [
        (GlmFamily::Gaussian, int(3), rat(1, 3)),
        (GlmFamily::Gamma, int(3), rat(4, 3)),
        (binomial, one(), one()),
    ] {
        let fit = family
            .fisher_scoring(&[vec![one()]], &[int(2)], &[int(2)], &dispersion)
            .unwrap();
        assert_eq!(fit.weights(), std::slice::from_ref(&expected));
        assert_eq!(fit.information().entry(0, 0).unwrap(), expected);
        assert_rational(&fit.score().entry(0, 0).unwrap(), 0, 1);
    }
}

#[test]
fn likelihood_ratio_wald_and_score_statistics_use_correct_scaling() {
    assert_rational(
        &likelihood_ratio_statistic(&int(-4), &int(-7)).unwrap(),
        6,
        1,
    );
    assert!(likelihood_ratio_statistic(&int(-7), &int(-4)).is_err());
    let matrix =
        SymbolicExprMatrix::from_rows(vec![vec![int(2), one()], vec![one(), int(2)]]).unwrap();
    assert_rational(&wald_statistic(&[one(), int(2)], &matrix).unwrap(), 2, 1);
    assert_rational(&score_statistic(&[one(), int(2)], &matrix).unwrap(), 2, 1);
    assert!(score_statistic(&[one()], &matrix).is_err());
}

#[test]
fn uniform_order_statistic_preserves_support_and_exact_cdf_pdf() {
    let law = Distribution::uniform(zero(), one()).unwrap();
    let quarter = rat(1, 4);
    let cdf = order_statistic_cdf(&law, 3, 2, &quarter).unwrap();
    let pdf = order_statistic_pdf(&law, 3, 2, &quarter).unwrap();
    assert_rational(cdf.default().unwrap(), 5, 32);
    assert_rational(pdf.default().unwrap(), 9, 8);
    assert_rational(
        order_statistic_cdf(&law, 3, 2, &int(2))
            .unwrap()
            .default()
            .unwrap(),
        1,
        1,
    );
    assert_rational(
        order_statistic_pdf(&law, 3, 1, &zero())
            .unwrap()
            .default()
            .unwrap(),
        3,
        1,
    );
    assert_rational(
        order_statistic_pdf(&law, 3, 1, &int(-1))
            .unwrap()
            .default()
            .unwrap(),
        0,
        1,
    );
    let x = Expr::symbol("x");
    let symbolic = order_statistic_pdf(&law, 3, 2, &x).unwrap();
    assert_eq!(symbolic.branches().len(), 2);
    assert_eq!(symbolic.branches()[0].condition, Predicate::negative(x));
}

#[test]
fn discrete_order_statistic_cdf_is_right_continuous_and_pdf_is_refused() {
    let law = Distribution::bernoulli(rat(1, 4)).unwrap();
    assert_rational(
        order_statistic_cdf(&law, 2, 2, &zero())
            .unwrap()
            .default()
            .unwrap(),
        9,
        16,
    );
    assert_rational(
        order_statistic_cdf(&law, 2, 1, &rat(1, 2))
            .unwrap()
            .default()
            .unwrap(),
        15,
        16,
    );
    assert_rational(
        order_statistic_cdf(&law, 2, 1, &one())
            .unwrap()
            .default()
            .unwrap(),
        1,
        1,
    );
    assert!(order_statistic_pdf(&law, 2, 1, &one()).is_err());
    assert!(matches!(
        order_statistic_cdf(&law, 2, 3, &one()),
        Err(InferenceError::InvalidOrder { .. })
    ));
}

fn normal_log_density(observation: &Symbol, parameters: &[Symbol; 2]) -> Expr {
    let v = positive(Expr::from(&parameters[1]), "variance").unwrap();
    let dx = sub(Expr::from(observation), Expr::from(&parameters[0]));
    mul([rat(-1, 2), add([log(v.clone()), div(pow(dx, 2), v)])])
}

fn assert_formula(actual: Expr, expected: Expr) {
    assert_eq!(
        actual,
        expected.with_conditions(actual.domain_conditions().iter().cloned())
    );
}

fn assert_rational(value: &Expr, n: i64, d: i64) {
    assert_eq!(value.as_rational(), rat(n, d).as_rational(), "{value}");
}

fn assert_numeric(value: &Expr, expected: f64) {
    let actual = evaluate_real(value, &BTreeMap::new(), BinaryPrecision::new(53).unwrap())
        .unwrap_or_else(|error| panic!("{value}: {error}"))
        .to_rational()
        .to_f64()
        .unwrap();
    assert!(
        (actual - expected).abs() < 1e-12,
        "expected {expected}, got {actual}: {value}"
    );
}
