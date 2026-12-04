use super::*;
use symrs::{REAL_ERF_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE};
use symrs_core::ExactConstant;

#[test]
fn gaussian_conditions_three_dimensions_in_observation_order() {
    let law = MultivariateNormal::new(
        integers([1, 2, 3]),
        matrix([[5, 2, 1], [2, 3, 0], [1, 0, 2]]),
    )
    .unwrap();
    let conditional = law.condition(&[2, 1], &integers([7, 5])).unwrap();
    assert_eq!(conditional.mean(), integers([5]));
    assert_eq!(conditional.covariance().entry(0, 0).unwrap(), rat(19, 6));
    let marginal = law.marginal(&[2, 0]).unwrap();
    assert_eq!(marginal.mean(), integers([3, 1]));
    assert_eq!(marginal.covariance(), &matrix([[2, 1], [1, 5]]));
    let other_conditional = law.condition(&[2], &integers([7])).unwrap();
    assert_eq!(other_conditional.mean(), integers([3, 2]));
    assert_eq!(
        other_conditional.covariance().entry(0, 0).unwrap(),
        rat(9, 2)
    );
    assert_eq!(other_conditional.covariance().entry(1, 0).unwrap(), int(2));
}

#[test]
fn gaussian_kl_distinguishes_direction_and_includes_exact_log_ratio() {
    let p = MultivariateNormal::new(
        integers([1, 2, 3]),
        matrix([[2, 1, 0], [1, 2, 0], [0, 0, 1]]),
    )
    .unwrap();
    let q = MultivariateNormal::new(
        integers([0, 0, 0]),
        SymbolicExprMatrix::identity(3).unwrap(),
    )
    .unwrap();
    assert_eq!(p.kl_divergence(&p).unwrap(), zero());
    assert_eq!(
        p.kl_divergence(&q).unwrap(),
        mul([rat(1, 2), add([int(16), log(rat(1, 3))])])
    );
    assert_eq!(
        q.kl_divergence(&p).unwrap(),
        mul([rat(1, 2), add([rat(31, 3), log(int(3))])])
    );
}

#[test]
fn gaussian_log_pdf_entropy_and_affine_pushforward_use_exact_parameters() {
    let law = MultivariateNormal::new(integers([2, -1]), matrix([[2, 1], [1, 3]])).unwrap();
    let pushed = law
        .affine_pushforward(&matrix([[1, 2]]), &integers([3]))
        .unwrap();
    assert_eq!(pushed.mean(), integers([3]));
    assert_eq!(pushed.covariance(), &matrix([[18]]));
    let normalization = add([log(mul([int(2), pi()])), log(int(18))]);
    assert_eq!(
        pushed.log_pdf(&integers([9])).unwrap(),
        mul([rat(-1, 2), add([int(2), normalization.clone()])])
    );
    assert_eq!(
        pushed.entropy(),
        mul([rat(1, 2), add([one(), normalization])])
    );
    assert!(
        law.affine_pushforward(&matrix([[1, 2], [2, 4]]), &integers([0, 0]))
            .is_err()
    );
}

#[test]
fn gaussian_retains_symbolic_positive_definiteness_and_observation_domains() {
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let source_guard = DomainCondition::NonZero(Expr::symbol("denominator"));
    let covariance = SymbolicExprMatrix::from_rows(vec![
        vec![a.clone(), b.clone()],
        vec![b, int(2).with_domain_condition(source_guard.clone())],
    ])
    .unwrap();
    let law = MultivariateNormal::new(integers([0, 0]), covariance).unwrap();
    let diagonal_guard = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [a]);
    let observation = Expr::symbol("v");
    let observation_guard =
        DomainCondition::predicate(REAL_ERF_DOMAIN_PREDICATE, [observation.clone()]);
    let marginal = law.marginal(&[0]).unwrap();
    let conditional = law.condition(&[1], &[observation]).unwrap();
    for expr in [law.entropy(), marginal.entropy(), conditional.entropy()] {
        assert!(expr.domain_conditions().contains(&diagonal_guard));
        assert!(expr.domain_conditions().contains(&source_guard));
    }
    assert!(
        conditional
            .entropy()
            .domain_conditions()
            .contains(&observation_guard)
    );
}

#[test]
fn gaussian_rejects_bad_shapes_indices_and_covariances() {
    assert!(MultivariateNormal::new(vec![], SymbolicExprMatrix::zeros(0, 0).unwrap()).is_err());
    assert!(MultivariateNormal::new(integers([0]), matrix([[1, 0], [0, 1]])).is_err());
    assert!(MultivariateNormal::new(integers([0, 0]), matrix([[1, 0], [1, 1]])).is_err());
    assert!(MultivariateNormal::new(integers([0, 0]), matrix([[1, 2], [2, 1]])).is_err());
    assert!(MultivariateNormal::new(integers([0, 0]), matrix([[-1, 0], [0, -1]])).is_err());
    let law = MultivariateNormal::new(integers([0, 0]), matrix([[1, 0], [0, 1]])).unwrap();
    assert!(law.log_pdf(&integers([1])).is_err());
    assert!(
        law.log_pdf(&[zero(), Expr::exact_constant(ExactConstant::ImaginaryUnit)])
            .is_err()
    );
    assert!(law.marginal(&[]).is_err());
    assert!(law.marginal(&[0, 0]).is_err());
    assert!(law.marginal(&[2]).is_err());
    assert!(law.condition(&[0, 1], &integers([0, 0])).is_err());
    assert!(law.condition(&[0], &integers([0, 0])).is_err());
    let other = MultivariateNormal::new(integers([0]), matrix([[1]])).unwrap();
    assert!(law.kl_divergence(&other).is_err());
}

#[test]
fn symbolic_gaussian_rejects_algebraically_singular_covariance_and_affine_map() {
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let sum = add([a.clone(), b.clone()]);
    let factored = mul([sum.clone(), sum.clone()]);
    let expanded = add([pow(a.clone(), 2), mul([int(2), a, b.clone()]), pow(b, 2)]);
    let singular = SymbolicExprMatrix::from_rows(vec![
        vec![factored.clone(), expanded.clone()],
        vec![factored.clone(), expanded],
    ])
    .unwrap();
    assert!(MultivariateNormal::new(integers([0, 0]), singular.clone()).is_err());
    let law = MultivariateNormal::new(integers([0, 0]), matrix([[1, 0], [0, 1]])).unwrap();
    assert!(
        law.affine_pushforward(&singular, &integers([0, 0]))
            .is_err()
    );
}

#[test]
fn dirichlet_updates_counts_and_computes_exact_moments() {
    let prior = Dirichlet::new(integers([1, 2, 3])).unwrap();
    let posterior = prior.observe_counts(&[2, 0, 4]).unwrap();
    assert_eq!(posterior.concentration(), integers([3, 2, 7]));
    assert_eq!(posterior.mean(), vec![rat(1, 4), rat(1, 6), rat(7, 12)]);
    assert_eq!(
        posterior.variance(),
        vec![rat(3, 208), rat(5, 468), rat(35, 1872)]
    );
    let covariance = posterior.covariance().unwrap();
    assert_eq!(covariance.entry(0, 0).unwrap(), rat(3, 208));
    assert_eq!(covariance.entry(0, 1).unwrap(), rat(-1, 312));
    assert_eq!(covariance.entry(1, 0).unwrap(), rat(-1, 312));
    assert!(prior.observe_counts(&[3]).is_err());
    assert!(Dirichlet::new(vec![]).is_err());
    assert!(Dirichlet::new(integers([0, 2])).is_err());
    assert_eq!(
        Dirichlet::new(integers([1]))
            .unwrap()
            .entropy()
            .unwrap()
            .without_conditions(),
        zero()
    );
}

#[test]
fn dirichlet_entropy_preserves_symbolic_prior_domains() {
    let alpha = Expr::symbol("alpha");
    let posterior = Dirichlet::new(vec![alpha.clone(), int(2)])
        .unwrap()
        .observe_counts(&[2, 2])
        .unwrap();
    let guard = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [alpha]);
    let entropy = posterior.entropy().unwrap();
    assert!(entropy.domain_conditions().contains(&guard));
    let fixed = Dirichlet::new(integers([1, 2])).unwrap();
    let expected = add([
        log_gamma(one()),
        log_gamma(int(2)),
        neg(log_gamma(int(3))),
        digamma(&int(3)).unwrap(),
        neg(digamma(&int(2)).unwrap()),
    ]);
    assert_eq!(fixed.entropy().unwrap(), expected);
}

#[test]
fn wishart_mean_component_variance_and_normalizer() {
    let law = Wishart::new(int(4), matrix([[2, 1], [1, 3]])).unwrap();
    assert_eq!(law.mean().unwrap(), matrix([[8, 4], [4, 12]]));
    assert_eq!(law.variance().unwrap(), matrix([[32, 28], [28, 72]]));
    let normalizer = add([
        mul([int(4), log(int(2))]),
        mul([int(2), log(int(5))]),
        mul([rat(1, 2), log(pi())]),
        log_gamma(int(2)),
        log_gamma(rat(3, 2)),
    ]);
    assert_eq!(law.log_normalizer(), normalizer);
    assert!(Wishart::new(one(), matrix([[1, 0], [0, 1]])).is_err());
    assert!(Wishart::new(int(3), matrix([[1, 1], [1, 1]])).is_err());
    let v = Expr::symbol("v");
    let nu = Expr::symbol("nu");
    let symbolic = Wishart::new(
        nu.clone(),
        SymbolicExprMatrix::from_rows(vec![vec![v.clone(), zero()], vec![zero(), one()]]).unwrap(),
    )
    .unwrap();
    let dof_guard = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [sub(nu, one())]);
    let scale_guard = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [v]);
    for value in [
        symbolic.mean().unwrap().domain_conditions().to_vec(),
        symbolic.variance().unwrap().domain_conditions().to_vec(),
        symbolic.log_normalizer().domain_conditions().to_vec(),
    ] {
        assert!(value.contains(&dof_guard));
        assert!(value.contains(&scale_guard));
    }
}

#[test]
fn normal_inverse_wishart_updates_centered_scatter_and_mean_shift() {
    let prior =
        NormalInverseWishart::new(integers([0, 0]), int(2), int(3), matrix([[1, 0], [0, 1]]))
            .unwrap();
    let samples = [integers([1, 2]), integers([3, 0])];
    let posterior = prior.observe(&samples).unwrap();
    assert_eq!(posterior.location(), &[one(), rat(1, 2)]);
    assert_eq!(posterior.kappa(), &int(4));
    assert_eq!(posterior.degrees_of_freedom(), &int(5));
    assert_eq!(posterior.scale(), &matrix([[7, 0], [0, 4]]));
    assert_eq!(
        posterior,
        prior
            .observe(&samples[..1])
            .unwrap()
            .observe(&samples[1..])
            .unwrap()
    );
    assert_eq!(prior.observe(&[]).unwrap(), prior);
    assert!(prior.observe(&[integers([1])]).is_err());
    assert!(NormalInverseWishart::new(integers([0]), zero(), one(), matrix([[1]])).is_err());
    assert!(
        NormalInverseWishart::new(integers([0, 0]), one(), one(), matrix([[1, 0], [0, 1]]))
            .is_err()
    );
}

fn integers<const N: usize>(values: [i64; N]) -> Vec<Expr> {
    values.map(int).into()
}

fn matrix<const R: usize, const C: usize>(values: [[i64; C]; R]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(values.into_iter().map(integers).collect()).unwrap()
}
