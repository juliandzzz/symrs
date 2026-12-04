use super::*;

fn q(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).unwrap()
}

fn activation(polynomial: &Expr) -> GaussianActivation {
    GaussianActivation::from_polynomial(&Polynomial::from_expr(polynomial).unwrap()).unwrap()
}

fn matrix(rows: Vec<Vec<Expr>>) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(rows).unwrap()
}

#[test]
fn mp_limit_includes_zero_atom_and_uses_the_z_derivative() {
    let result = isotropic_ridge_limit(&q(2, 1), &q(3, 2), &q(14, 1), &q(7, 1)).unwrap();
    assert_eq!(result.stieltjes, q(1, 2));
    assert_eq!(result.stieltjes_derivative, q(2, 7));
    assert_eq!(result.risk.squared_bias, q(9, 1));
    assert_eq!(result.risk.variance, q(1, 1));
    assert_eq!(result.risk.total(), q(10, 1));
}

#[test]
fn mp_limit_retains_exact_radicals_for_symbolic_parameters() {
    let gamma = Expr::symbol("gamma");
    let lambda = Expr::symbol("lambda");
    let result = isotropic_ridge_limit(&gamma, &lambda, &q(1, 1), &q(1, 1)).unwrap();
    let b = &lambda + 1 - &gamma;
    let root = Expr::pow_rational(
        &b * &b + &gamma * &lambda * 4,
        BigRational::new(1.into(), 2.into()),
    )
    .unwrap();
    assert_eq!(result.stieltjes, q(2, 1).div(&(b + root)).unwrap());
}

#[test]
fn mp_limit_rejects_invalid_exact_parameters() {
    let one = q(1, 1);
    assert!(matches!(
        isotropic_ridge_limit(&q(0, 1), &one, &one, &one),
        Err(RiskError::Nonpositive("aspect ratio"))
    ));
    assert!(matches!(
        isotropic_ridge_limit(&one, &q(-1, 1), &one, &one),
        Err(RiskError::Nonpositive("penalty"))
    ));
    assert!(matches!(
        isotropic_ridge_limit(&one, &one, &q(-1, 1), &one),
        Err(RiskError::Negative("signal power"))
    ));
    assert!(matches!(
        isotropic_ridge_limit(&one, &one, &one, &q(-1, 1)),
        Err(RiskError::Negative("noise variance"))
    ));
}

#[test]
fn stein_decomposition_matches_gaussian_moments_and_nonlinear_covariance() {
    let t = Expr::symbol("t");
    // f = 3 + 2 He_1 + 3 He_2 + He_3.
    let f = activation(&(t.pow_i64(3).unwrap() + t.pow_i64(2).unwrap() * 3 - &t));
    assert_eq!(f.mean(), &BigRational::from_integer(3.into()));
    assert_eq!(f.linear_coefficient(), &BigRational::from_integer(2.into()));
    assert_eq!(f.residual_variance(), BigRational::from_integer(24.into()));
    assert!(!f.has_no_quadratic_hermite_term());
    assert_eq!(f.centered_covariance(&q(-1, 2)).unwrap(), q(7, 4));
    assert_eq!(f.centered_covariance(&q(1, 1)).unwrap(), q(28, 1));
    assert!(matches!(
        f.centered_covariance(&q(11, 10)),
        Err(RiskError::InvalidCorrelation)
    ));
}

#[test]
fn stein_decomposition_handles_constants_and_rejects_unscoped_activations() {
    let f = activation(&q(5, 2));
    assert_eq!(f.mean(), &BigRational::new(5.into(), 2.into()));
    assert!(f.linear_coefficient().is_zero());
    assert!(f.residual_variance().is_zero());
    assert!(f.has_no_quadratic_hermite_term());
    assert_eq!(f.centered_covariance(&q(-1, 1)).unwrap(), q(0, 1));

    let t = Expr::symbol("t");
    let degree_33 = Polynomial::from_expr(&t.pow_i64(33).unwrap()).unwrap();
    assert!(matches!(
        GaussianActivation::from_polynomial(&degree_33),
        Err(RiskError::ActivationDegree(33))
    ));
    let bivariate = Polynomial::from_expr(&(&t + Expr::symbol("s"))).unwrap();
    assert!(matches!(
        GaussianActivation::from_polynomial(&bivariate),
        Err(RiskError::MultivariateActivation)
    ));
}

#[test]
fn correlated_cubic_features_and_surrogate_are_distinct_at_finite_dimension() {
    let t = Expr::symbol("t");
    let f = activation(&(t.pow_i64(3).unwrap() - &t * 2));
    assert!(f.has_no_quadratic_hermite_term());
    let w = matrix(vec![vec![q(1, 1), q(0, 1)], vec![q(3, 5), q(4, 5)]]);
    let beta = matrix(vec![vec![q(1, 1)], vec![q(2, 1)]]);
    let population = RandomFeaturePopulation::new(&f, &w, &beta).unwrap();
    let actual = population
        .test_covariance(FeatureTestLaw::Nonlinear)
        .unwrap();
    let gaussian = population
        .test_covariance(FeatureTestLaw::GaussianSurrogate)
        .unwrap();
    assert_eq!(actual.entry(0, 0).unwrap(), q(7, 1));
    assert_eq!(gaussian.entry(0, 0).unwrap(), q(7, 1));
    assert_eq!(actual.entry(0, 1).unwrap(), q(237, 125));
    assert_eq!(gaussian.entry(0, 1).unwrap(), q(3, 5));

    // The single latent training point (-1, -1/2) gives F = [1 1], y₀ = -2.
    let features = matrix(vec![vec![q(1, 1), q(1, 1)]]);
    let labels = matrix(vec![vec![q(-2, 1)]]);
    let evaluate = |law| {
        population
            .ridge_risk(&features, &labels, &q(1, 1), &q(1, 1), law)
            .unwrap()
    };
    let actual_risk = evaluate(FeatureTestLaw::Nonlinear);
    let gaussian_risk = evaluate(FeatureTestLaw::GaussianSurrogate);
    assert_eq!(gaussian_risk.squared_bias, q(721, 45));
    assert_eq!(gaussian_risk.variance, q(76, 45));
    assert_eq!(
        actual_risk.squared_bias - gaussian_risk.squared_bias,
        q(144, 125)
    );
    assert_eq!(actual_risk.variance - gaussian_risk.variance, q(36, 125));
}

#[test]
fn conditional_ridge_regularizes_by_n_lambda_and_excludes_test_noise() {
    let t = Expr::symbol("t");
    let f = activation(&(t.pow_i64(3).unwrap() - &t * 2));
    let w = SymbolicExprMatrix::identity(2).unwrap();
    let teacher = matrix(vec![vec![q(1, 1)], vec![q(2, 1)]]);
    let population = RandomFeaturePopulation::new(&f, &w, &teacher).unwrap();
    let labels = matrix(vec![vec![q(-1, 1)], vec![q(-2, 1)]]);
    let risk = population
        .ridge_risk(&w, &labels, &q(1, 1), &q(2, 1), FeatureTestLaw::Nonlinear)
        .unwrap();
    assert_eq!(risk.squared_bias, q(110, 9));
    assert_eq!(risk.variance, q(28, 9));
    assert_eq!(risk.total(), q(46, 3));
}

#[test]
fn cubic_gaussian_surrogate_limit_counts_unlearnable_signal_as_training_noise() {
    let t = Expr::symbol("t");
    let cubic = activation(&(t.pow_i64(3).unwrap() - &t * 3));
    let risk = cubic
        .isotropic_gaussian_surrogate_limit(&q(1, 1), &q(3, 1), &q(4, 1), &q(2, 1))
        .unwrap();
    assert_eq!(risk.squared_bias, q(4, 1));
    assert_eq!(risk.variance, q(2, 1));
    assert_eq!(risk.total(), q(6, 1));
    let linear = activation(&t);
    assert!(matches!(
        linear.isotropic_gaussian_surrogate_limit(&q(1, 1), &q(3, 1), &q(4, 1), &q(2, 1)),
        Err(RiskError::NonIsotropicSurrogate)
    ));
}

#[test]
fn orthonormal_projection_equivalence_includes_linear_and_nonlinear_energy() {
    let t = Expr::symbol("t");
    // f = He_1 + He_3, hence s² = 1 + 6 = 7 and λ/s² = 1/2.
    let f = activation(&(t.pow_i64(3).unwrap() - &t * 2));
    let risk = f
        .orthonormal_projection_ridge_limit(&q(1, 1), &q(7, 2), &q(4, 1), &q(2, 1))
        .unwrap();
    assert_eq!(risk.squared_bias, q(4, 1));
    assert_eq!(risk.variance, q(2, 1));
    let constant = activation(&q(5, 1));
    assert!(matches!(
        constant.orthonormal_projection_ridge_limit(&q(1, 1), &q(7, 2), &q(4, 1), &q(2, 1)),
        Err(RiskError::ConstantActivation)
    ));
}

#[test]
fn random_feature_risk_enforces_input_shapes_and_theorem_domains() {
    let f = activation(&Expr::symbol("t"));
    let one = matrix(vec![vec![q(1, 1)]]);
    let two = matrix(vec![vec![q(2, 1)]]);
    assert!(matches!(
        RandomFeaturePopulation::new(&f, &two, &one),
        Err(RiskError::NonUnitDirection(0))
    ));
    let population = RandomFeaturePopulation::new(&f, &one, &one).unwrap();
    let wrong = matrix(vec![vec![q(1, 1), q(1, 1)]]);
    assert!(matches!(
        population.ridge_risk(&wrong, &one, &q(1, 1), &q(0, 1), FeatureTestLaw::Nonlinear),
        Err(RiskError::Shape(_))
    ));
    assert!(matches!(
        population.ridge_risk(&one, &one, &q(0, 1), &q(0, 1), FeatureTestLaw::Nonlinear),
        Err(RiskError::Nonpositive("penalty"))
    ));
}
