use std::collections::BTreeMap;

use num_traits::ToPrimitive;
use symrs::Assumptions;
use symrs::math::{
    BinaryPrecision, PiecewiseEvaluation, REAL_POSITIVE_DOMAIN_PREDICATE, evaluate_real,
};
use symrs_core::{DomainCondition, Expr, Symbol};

use crate::bayes::{BetaPrior, GammaPrior, NormalInverseGamma, NormalKnownVariance};
use crate::expressions::{add, complement, div, exp, i, int, mul, one, pi, rat, sqrt, zero};
use crate::info::shannon_entropy;
use crate::{Distribution, MAX_EXACT_COUNT, ProbabilityError};

#[test]
fn probability_support_rejects_bad_parameters_and_keeps_symbolic_conditions() {
    assert!(Distribution::bernoulli(rat(3, 2)).is_err());
    assert!(Distribution::normal(zero(), int(-1)).is_err());
    assert!(Distribution::uniform(int(2), int(2)).is_err());
    assert!(Distribution::normal(mul([int(2), i()]), one()).is_err());
    assert!(
        Distribution::normal(zero(), one())
            .unwrap()
            .cdf(&i())
            .is_err()
    );
    let r = Expr::symbol("r");
    let law = Distribution::exponential(r.clone()).unwrap();
    let expected = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [r]);
    assert!(law.mean().unwrap().domain_conditions().contains(&expected));
    let negative = law.pdf(&int(-1)).unwrap();
    let value = negative.default().unwrap();
    assert_rational(value, 0, 1);
    assert!(value.domain_conditions().contains(&expected));
    let symbolic = law.pdf(&Expr::symbol("x")).unwrap();
    assert_eq!(symbolic.branches().len(), 1);
}

#[test]
fn probability_densities_masses_and_cdfs_use_correct_boundaries() {
    let normal = Distribution::normal(zero(), one()).unwrap();
    assert_rational(normal.cdf(&zero()).unwrap().default().unwrap(), 1, 2);
    let lognormal = Distribution::log_normal(zero(), one()).unwrap();
    assert_rational(lognormal.cdf(&zero()).unwrap().default().unwrap(), 0, 1);
    assert_rational(lognormal.cdf(&one()).unwrap().default().unwrap(), 1, 2);
    let gamma = Distribution::gamma(int(2), int(3)).unwrap();
    assert_eq!(
        gamma.pdf(&one()).unwrap().default(),
        Some(&mul([int(9), exp(int(-3))]))
    );
    let beta = Distribution::beta(int(2), int(2)).unwrap();
    assert_rational(beta.pdf(&rat(1, 2)).unwrap().default().unwrap(), 3, 2);
    let uniform = Distribution::uniform(int(-2), int(3)).unwrap();
    assert_rational(uniform.pdf(&int(-2)).unwrap().default().unwrap(), 1, 5);
    assert_rational(uniform.cdf(&int(4)).unwrap().default().unwrap(), 1, 1);
    let poisson = Distribution::poisson(int(2)).unwrap();
    assert_eq!(poisson.pmf(2).unwrap(), mul([int(2), exp(int(-2))]));
    assert_eq!(
        poisson.cdf(&rat(1, 2)).unwrap().default(),
        Some(&exp(int(-2)))
    );
    assert!(matches!(
        poisson.pmf(MAX_EXACT_COUNT as i64 + 1),
        Err(ProbabilityError::CountLimit { .. })
    ));
    let geometric = Distribution::geometric(rat(1, 4)).unwrap();
    assert_rational(&geometric.pmf(0).unwrap(), 0, 1);
    assert_rational(&geometric.pmf(2).unwrap(), 3, 16);
    assert_rational(geometric.cdf(&rat(5, 2)).unwrap().default().unwrap(), 7, 16);
    let binomial = Distribution::binomial(5, rat(1, 2)).unwrap();
    assert_rational(&binomial.pmf(2).unwrap(), 5, 16);
    assert_rational(binomial.cdf(&int(5)).unwrap().default().unwrap(), 1, 1);
    let bernoulli = Distribution::bernoulli(rat(1, 4)).unwrap();
    assert_rational(bernoulli.cdf(&zero()).unwrap().default().unwrap(), 3, 4);
    assert_rational(bernoulli.cdf(&one()).unwrap().default().unwrap(), 1, 1);
    assert!(bernoulli.pdf(&one()).is_err());
    assert!(normal.pmf(0).is_err());
}

#[test]
fn probability_transforms_enforce_convergence_and_monotone_image() {
    let exponential = Distribution::exponential(int(2)).unwrap();
    assert_rational(&exponential.mgf(&one()).unwrap(), 2, 1);
    assert!(exponential.mgf(&int(2)).is_err());
    assert_rational(&exponential.cgf(&zero()).unwrap(), 0, 1);
    let cauchy = Distribution::cauchy(zero(), int(2)).unwrap();
    assert!(cauchy.mgf(&zero()).is_err());
    assert_eq!(cauchy.cf(&int(-1)).unwrap(), exp(int(-2)));
    assert!(cauchy.mean().is_err());
    let uniform = Distribution::uniform(zero(), one()).unwrap();
    let y = Expr::symbol("y");
    let inverse = add([one(), mul([rat(-1, 2), y.clone()])]);
    let pdf = uniform
        .transformed_pdf(y.as_symbol().unwrap(), &inverse, Some(zero()), Some(int(2)))
        .unwrap();
    let mut assumptions = Assumptions::default();
    assumptions
        .assume(symrs::Predicate::negative(y.clone()), true)
        .unwrap();
    let PiecewiseEvaluation::Selected { value, .. } = pdf.evaluate(&assumptions) else {
        panic!("expected lower branch");
    };
    assert_rational(&value, 0, 1);
    assert_rational(pdf.default().unwrap(), 1, 2);
    assert!(matches!(
        uniform.transformed_pdf(y.as_symbol().unwrap(), &one(), None, None),
        Err(ProbabilityError::ConstantInverse)
    ));
}

#[test]
fn probability_moments_and_independent_sums_use_consistent_parameterizations() {
    let normal = Distribution::normal(int(2), int(3)).unwrap();
    let sum = normal.independent_sum(&normal).unwrap();
    assert_rational(&sum.mean().unwrap(), 4, 1);
    assert_rational(&sum.variance().unwrap(), 6, 1);
    assert_rational(&sum.kurtosis().unwrap(), 3, 1);
    let e = Distribution::exponential(int(3)).unwrap();
    let g = Distribution::gamma(int(2), int(3)).unwrap();
    assert_eq!(e.independent_sum(&e).unwrap(), g);
    assert_rational(&e.independent_sum(&g).unwrap().mean().unwrap(), 1, 1);
    assert!(
        g.independent_sum(&Distribution::gamma(int(2), int(4)).unwrap())
            .is_err()
    );
    let p = Distribution::poisson(int(3)).unwrap();
    assert_rational(&p.independent_sum(&p).unwrap().mean().unwrap(), 6, 1);
    let chi = Distribution::chi_squared(int(8)).unwrap();
    assert_rational(&chi.skewness().unwrap(), 1, 1);
    assert_rational(&chi.excess_kurtosis().unwrap(), 3, 2);
    let atom = Distribution::binomial(8, one()).unwrap();
    assert_rational(&atom.pmf(8).unwrap(), 1, 1);
    assert!(atom.skewness().is_err());
    assert_rational(&atom.variance().unwrap(), 0, 1);
}

#[test]
fn beta_shapes_reject_contradictory_symbolic_domains() {
    let x = Expr::symbol("x");
    let negative = mul([int(-1), x.clone()]);
    for beta in [
        negative.clone(),
        add([negative.clone(), int(-1)]),
        add([negative.clone(), int(-2)]),
        add([negative, int(-3)]),
        int(-1).div(&x).unwrap(),
    ] {
        assert!(matches!(
            Distribution::beta(x.clone(), beta.clone()),
            Err(ProbabilityError::InvalidParameter(_))
        ));
        assert!(matches!(
            BetaPrior::new(x.clone(), beta),
            Err(ProbabilityError::InvalidParameter(_))
        ));
    }
}

#[test]
fn symbolic_beta_moments_and_empty_predictive_mass_retain_both_domains() {
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let prior = BetaPrior::new(a.clone(), b.clone()).unwrap();
    let law = prior.distribution();
    let empty = prior.predictive_binomial(0, 0).unwrap();
    assert_rational(&empty, 1, 1);
    for result in [
        empty,
        prior.predictive_binomial(1, 0).unwrap(),
        prior.predictive_binomial(0, 1).unwrap(),
        law.mean().unwrap(),
        law.variance().unwrap(),
        law.skewness().unwrap(),
        law.kurtosis().unwrap(),
    ] {
        for shape in [a.clone(), b.clone()] {
            let guard = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [shape]);
            assert!(result.domain_conditions().contains(&guard));
        }
    }
}

#[test]
fn contradictory_normal_scales_fail_without_panicking() {
    let variance = int(-1).div(&pi()).unwrap();
    let normal = Distribution::normal(zero(), variance).unwrap();
    assert!(normal.pdf(&zero()).is_err());
    let x = Expr::symbol("x");
    let opposite = mul([int(-1), x.clone()]);
    let first = Distribution::normal(zero(), opposite.clone()).unwrap();
    let second = Distribution::normal(zero(), x.clone()).unwrap();
    assert!(first.independent_ratio(&second).is_err());
    assert!(first.independent_sum(&second).is_err());
    let first = Distribution::gamma(x, one()).unwrap();
    let second = Distribution::gamma(opposite, one()).unwrap();
    assert!(first.independent_sum(&second).is_err());
}

#[test]
fn normal_predictive_laws_reject_cancelled_scales() {
    let x = Expr::symbol("x");
    let opposite = mul([int(-1), x.clone()]);
    for variance in [opposite.clone(), add([opposite, int(-1)])] {
        assert!(matches!(
            NormalKnownVariance::new(zero(), x.clone(), variance),
            Err(ProbabilityError::InvalidParameter(_))
        ));
    }
    let scale = mul([int(-1), x.clone()])
        .div(&add([x.clone(), one()]))
        .unwrap();
    let prior = NormalInverseGamma::new(zero(), x, one(), scale).unwrap();
    assert!(matches!(
        prior.predictive_pdf(&zero()),
        Err(ProbabilityError::InvalidParameter(_))
    ));
    let scale = int(-1).div(&pi()).unwrap();
    let prior = NormalInverseGamma::new(zero(), one(), one(), scale).unwrap();
    assert!(prior.predictive_pdf(&zero()).is_err());
}

#[test]
fn symbolic_predictive_cdf_preserves_both_variance_domains() {
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let prior = NormalKnownVariance::new(zero(), a.clone(), b.clone()).unwrap();
    let cdf = prior.predictive().cdf(&zero()).unwrap();
    let center = cdf.default().unwrap();
    assert_rational(center, 1, 2);
    for variance in [a, b] {
        let guard = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [variance]);
        assert!(center.domain_conditions().contains(&guard));
    }
}

#[test]
fn probability_beta_conjugacy_and_prediction_are_rational() {
    let prior = BetaPrior::new(int(2), int(3)).unwrap();
    let posterior = prior.observe_binomial(3, 5).unwrap();
    assert_eq!(
        posterior.distribution(),
        Distribution::beta(int(5), int(5)).unwrap()
    );
    assert_rational(&posterior.distribution().mean().unwrap(), 1, 2);
    assert_rational(&posterior.distribution().variance().unwrap(), 1, 44);
    assert_rational(&posterior.predictive_bernoulli().pmf(1).unwrap(), 1, 2);
    assert_rational(&posterior.predictive_binomial(1, 2).unwrap(), 5, 11);
    assert_eq!(
        prior.observe_bernoulli(true),
        prior.observe_binomial(1, 1).unwrap()
    );
    assert!(prior.observe_binomial(2, 1).is_err());
    let alpha = Expr::symbol("a");
    let symbolic = BetaPrior::new(alpha.clone(), one())
        .unwrap()
        .observe_bernoulli(true);
    let mean = symbolic.distribution().mean().unwrap();
    assert!(
        mean.domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [alpha]
            ))
    );
}

#[test]
fn probability_gamma_poisson_and_normal_normal_conjugacy() {
    let posterior = GammaPrior::new(int(2), int(3))
        .unwrap()
        .observe_poisson(4, 2)
        .unwrap();
    assert_eq!(
        posterior.distribution(),
        Distribution::gamma(int(6), int(5)).unwrap()
    );
    assert_rational(&posterior.distribution().mean().unwrap(), 6, 5);
    assert_rational(&posterior.distribution().variance().unwrap(), 6, 25);
    assert_rational(&posterior.predictive_pmf(0).unwrap(), 15625, 46656);
    assert_eq!(posterior.predictive_pmf(0), posterior.predictive_pmf(1));
    let known = NormalKnownVariance::new(zero(), int(2), int(2)).unwrap();
    let posterior = known.observe(&[int(3), zero()]).unwrap();
    assert_rational(&posterior.distribution().mean().unwrap(), 1, 1);
    assert_rational(&posterior.distribution().variance().unwrap(), 2, 3);
    assert_rational(&posterior.predictive().variance().unwrap(), 8, 3);
}

#[test]
fn probability_normal_inverse_gamma_updates_both_marginals_and_student_t_prediction() {
    let prior = NormalInverseGamma::new(zero(), one(), int(2), int(3)).unwrap();
    let posterior = prior.observe(&[int(2), int(4)]).unwrap();
    assert_eq!(
        posterior,
        NormalInverseGamma::new(int(2), int(3), int(3), int(7)).unwrap()
    );
    assert_rational(&posterior.mean().unwrap(), 2, 1);
    assert_rational(&posterior.variance().unwrap(), 7, 6);
    assert_rational(&posterior.variance_mean().unwrap(), 7, 2);
    assert_rational(&posterior.variance_variance().unwrap(), 49, 4);
    assert_rational(&posterior.predictive_variance().unwrap(), 14, 3);
    assert_rational(&posterior.predictive_mean().unwrap(), 2, 1);
    let center = posterior.predictive_pdf(&int(2)).unwrap();
    let normalization = mul([int(2), sqrt(mul([rat(56, 3), pi()]))]);
    assert_eq!(
        center.default(),
        Some(&div(Expr::apply("gamma", [rat(7, 2)]), normalization)),
    );
    assert!(prior.variance_variance().is_err());
}

#[test]
fn probability_information_kl_matches_formulas_and_is_nonnegative() {
    assert!(shannon_entropy(&[rat(1, 2)]).is_err());
    assert!(
        (numeric(&shannon_entropy(&[rat(1, 2), zero(), rat(1, 2)]).unwrap()) - 2f64.ln()).abs()
            < 1e-14
    );
    let normal_a = Distribution::normal(zero(), int(2)).unwrap();
    let normal_b = Distribution::normal(int(3), int(2)).unwrap();
    assert_rational(&normal_a.kl_divergence(&normal_b).unwrap(), 9, 4);
    assert_rational(&normal_a.kl_divergence(&normal_a).unwrap(), 0, 1);
    let exponential_a = Distribution::exponential(one()).unwrap();
    let exponential_b = Distribution::exponential(int(2)).unwrap();
    let gamma_a = Distribution::gamma(int(2), one()).unwrap();
    let gamma_b = Distribution::gamma(int(2), int(2)).unwrap();
    let bernoulli_a = Distribution::bernoulli(rat(1, 4)).unwrap();
    let bernoulli_b = Distribution::bernoulli(rat(1, 2)).unwrap();
    let poisson_a = Distribution::poisson(one()).unwrap();
    let poisson_b = Distribution::poisson(int(2)).unwrap();
    for (p, q, expected) in [
        (&exponential_a, &exponential_b, 1.0 - 2f64.ln()),
        (&gamma_a, &gamma_b, 2.0 - 2.0 * 2f64.ln()),
        (
            &bernoulli_a,
            &bernoulli_b,
            0.25 * 0.5f64.ln() + 0.75 * 1.5f64.ln(),
        ),
        (&poisson_a, &poisson_b, 1.0 - 2f64.ln()),
    ] {
        let actual = numeric(&p.kl_divergence(q).unwrap());
        assert!(
            actual > 0.0 && (actual - expected).abs() < 1e-13,
            "{actual} vs {expected}"
        );
        assert!(numeric(&q.kl_divergence(p).unwrap()) > 0.0);
    }
    let atom = Distribution::poisson(zero()).unwrap();
    assert_rational(&atom.kl_divergence(&poisson_b).unwrap(), 2, 1);
    assert_eq!(
        poisson_b.kl_divergence(&atom).unwrap(),
        Expr::symbol("Infinity")
    );
    assert_rational(&atom.entropy().unwrap(), 0, 1);
    assert_rational(
        &Distribution::uniform(zero(), one())
            .unwrap()
            .entropy()
            .unwrap(),
        0,
        1,
    );
}

#[test]
fn probability_fisher_and_cramer_rao_bounds_use_declared_coordinates() {
    let normal = Distribution::normal(zero(), int(3))
        .unwrap()
        .fisher_information()
        .unwrap();
    assert_rational(&normal.entry(0, 0).unwrap(), 1, 3);
    assert_rational(&normal.entry(0, 1).unwrap(), 0, 1);
    assert_rational(&normal.entry(1, 1).unwrap(), 1, 18);
    let bound = normal.inverse().unwrap();
    assert_rational(&bound.entry(0, 0).unwrap(), 3, 1);
    assert_rational(&bound.entry(1, 1).unwrap(), 18, 1);
    let exponential = Distribution::exponential(int(3))
        .unwrap()
        .fisher_information()
        .unwrap();
    assert_rational(&exponential.entry(0, 0).unwrap(), 1, 9);
    // For estimating g(r)=1/r, the bound is g'(r)^2 / I(r) = Var(X).
    assert_rational(
        &mul([
            rat(1, 81),
            exponential.inverse().unwrap().entry(0, 0).unwrap(),
        ]),
        1,
        9,
    );
    let poisson = Distribution::poisson(int(3))
        .unwrap()
        .fisher_information()
        .unwrap();
    assert_rational(&poisson.inverse().unwrap().entry(0, 0).unwrap(), 3, 1);
    let gamma = Distribution::gamma(int(2), int(3))
        .unwrap()
        .fisher_information()
        .unwrap();
    let aa = numeric(&gamma.entry(0, 0).unwrap());
    assert!((aa - (std::f64::consts::PI.powi(2) / 6.0 - 1.0)).abs() < 1e-14);
    assert_rational(&gamma.entry(0, 1).unwrap(), -1, 3);
    assert_eq!(gamma.entry(0, 1), gamma.entry(1, 0));
    assert_rational(&gamma.entry(1, 1).unwrap(), 2, 9);
    assert!(aa * 2.0 / 9.0 - 1.0 / 9.0 > 0.0);
    assert!(
        Distribution::poisson(zero())
            .unwrap()
            .fisher_information()
            .is_err()
    );
}

#[test]
fn probability_symbolic_mass_respects_count_support_and_endpoint_conventions() {
    let k = Expr::symbol("k");
    let p = Expr::symbol("p");
    let binomial = Distribution::binomial(4, p).unwrap();
    let pmf = binomial.pmf_at(&k).unwrap();
    let mut assumptions = Assumptions::new();
    assumptions
        .assume(symrs::Predicate::equal(k.clone(), int(4)), true)
        .unwrap();
    for branch in &pmf.branches()[..1] {
        assumptions.assume(branch.condition.clone(), false).unwrap();
    }
    let PiecewiseEvaluation::Selected {
        branch_index,
        value,
        ..
    } = pmf.evaluate(&assumptions)
    else {
        panic!("expected endpoint branch");
    };
    assert_eq!(branch_index, Some(1));
    assert!(value.contains_symbol(&Symbol::new("p")));
    assert_rational(
        binomial.pmf_at(&rat(3, 2)).unwrap().default().unwrap(),
        0,
        1,
    );
    assert_rational(binomial.pmf_at(&int(5)).unwrap().default().unwrap(), 0, 1);
    assert_eq!(
        binomial.pmf_at(&int(2)).unwrap().default(),
        Some(&binomial.pmf(2).unwrap())
    );
    let poisson = Distribution::poisson(int(2)).unwrap();
    let pmf = poisson.pmf_at(&k).unwrap();
    assert_eq!(pmf.branches()[0].value.as_rational(), None);
    assert!(matches!(
        pmf.branches()[2].condition,
        symrs::Predicate::NotEqual { .. }
    ));
}

#[test]
fn divergent_geometric_mgf_cannot_be_evaluated_as_finite() {
    let law = Distribution::geometric(rat(1, 2)).unwrap();
    match law.mgf(&one()) {
        Ok(value) => assert!(
            evaluate_real(&value, &BTreeMap::new(), BinaryPrecision::new(53).unwrap()).is_err()
        ),
        Err(error) => assert!(matches!(error, ProbabilityError::InvalidParameter(_))),
    }
    let deterministic = Distribution::geometric(one()).unwrap();
    assert_eq!(deterministic.mgf(&one()).unwrap(), exp(one()));
}

#[test]
fn binomial_convolution_requires_common_probability_and_representable_count() {
    let p = rat(1, 3);
    let a = Distribution::binomial(2, p.clone()).unwrap();
    let b = Distribution::binomial(3, p.clone()).unwrap();
    let sum = a.independent_sum(&b).unwrap();
    assert_eq!(sum, Distribution::binomial(5, p.clone()).unwrap());
    assert_rational(&sum.pmf(2).unwrap(), 80, 243);
    assert!(
        a.independent_sum(&Distribution::binomial(3, rat(1, 2)).unwrap())
            .is_err()
    );
    assert!(
        a.independent_sum(&Distribution::binomial(u64::MAX, p).unwrap())
            .is_err()
    );
}

#[test]
fn independent_centered_normal_ratio_has_cauchy_scale() {
    let standard = Distribution::normal(zero(), one()).unwrap();
    let ratio = standard.independent_ratio(&standard).unwrap();
    assert_eq!(ratio, Distribution::cauchy(zero(), one()).unwrap());
    assert_rational(ratio.cdf(&one()).unwrap().default().unwrap(), 3, 4);
    assert_rational(ratio.cdf(&zero()).unwrap().default().unwrap(), 1, 2);
    assert_rational(ratio.cdf(&int(-1)).unwrap().default().unwrap(), 1, 4);
    let numerator = Distribution::normal(zero(), int(16)).unwrap();
    let denominator = Distribution::normal(zero(), int(4)).unwrap();
    assert_eq!(
        numerator.independent_ratio(&denominator).unwrap(),
        Distribution::cauchy(zero(), int(2)).unwrap()
    );
    let noncentered = Distribution::normal(one(), one()).unwrap();
    assert!(standard.independent_ratio(&noncentered).is_err());
}

#[test]
fn uniform_kl_depends_on_directed_support_containment() {
    let a = Distribution::uniform(zero(), one()).unwrap();
    let b = Distribution::uniform(zero(), int(2)).unwrap();
    let c = Distribution::uniform(one(), int(2)).unwrap();
    assert_eq!(a.kl_divergence(&b).unwrap(), Expr::apply("log", [int(2)]));
    assert_eq!(b.kl_divergence(&a).unwrap(), Expr::symbol("Infinity"));
    assert_eq!(a.kl_divergence(&c).unwrap(), Expr::symbol("Infinity"));
    let translated = Expr::symbol("offset");
    let inner =
        Distribution::uniform(translated.clone(), add([translated.clone(), one()])).unwrap();
    let outer = Distribution::uniform(translated.clone(), add([translated, int(2)])).unwrap();
    assert!(
        (numeric(&inner.kl_divergence(&outer).unwrap().without_conditions()) - 2f64.ln()).abs()
            < 1e-14
    );
    assert!(a.kl_divergence(&outer).is_err());
}

#[test]
fn gamma_rate_law_exposes_unit_poisson_predictive_mass() {
    let posterior = GammaPrior::new(int(2), one())
        .unwrap()
        .observe_poisson(6, 3)
        .unwrap();
    let law = posterior.distribution();
    assert_rational(&law.predictive_pmf(1).unwrap(), 524288, 1953125);
    assert_eq!(law.predictive_pmf(0), posterior.predictive_pmf(0));
    assert!(matches!(
        law.predictive_pmf(MAX_EXACT_COUNT + 1),
        Err(ProbabilityError::CountLimit { .. })
    ));
    assert!(
        Distribution::poisson(one())
            .unwrap()
            .predictive_pmf(1)
            .is_err()
    );
}

#[test]
fn bounded_integer_shapes_reduce_beta_and_gamma_cdfs() {
    let beta = Distribution::beta(int(2), int(3)).unwrap();
    assert_rational(beta.cdf(&rat(1, 2)).unwrap().default().unwrap(), 11, 16);
    assert_rational(beta.cdf(&zero()).unwrap().default().unwrap(), 0, 1);
    let gamma = Distribution::gamma(int(3), int(2)).unwrap();
    let survival = mul([int(5), exp(int(-2))]);
    assert_eq!(
        gamma.cdf(&one()).unwrap().default(),
        Some(&complement(survival.clone()))
    );
    let poisson = Distribution::poisson(int(2)).unwrap();
    assert_eq!(poisson.cdf(&int(2)).unwrap().default(), Some(&survival));
    assert_rational(gamma.cdf(&zero()).unwrap().default().unwrap(), 0, 1);
    let fractional = Distribution::beta(rat(3, 2), int(3)).unwrap();
    assert_eq!(
        fractional.cdf(&rat(1, 2)).unwrap().default(),
        Some(&Expr::apply(
            "BetaRegularized",
            [rat(1, 2), rat(3, 2), int(3)]
        ))
    );
    let large = Distribution::beta(int(MAX_EXACT_COUNT), int(2)).unwrap();
    assert_eq!(
        large.cdf(&rat(1, 2)).unwrap().default(),
        Some(&Expr::apply(
            "BetaRegularized",
            [rat(1, 2), int(MAX_EXACT_COUNT), int(2)]
        ))
    );
}

fn assert_rational(value: &Expr, n: i64, d: i64) {
    assert_eq!(value.as_rational(), rat(n, d).as_rational(), "{value}");
}

fn numeric(expression: &Expr) -> f64 {
    evaluate_real(
        expression,
        &BTreeMap::<Symbol, _>::new(),
        BinaryPrecision::new(192).unwrap(),
    )
    .unwrap_or_else(|error| panic!("{expression}: {error}"))
    .to_rational()
    .to_f64()
    .unwrap()
}
