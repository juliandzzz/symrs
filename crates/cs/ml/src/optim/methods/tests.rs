use symrs::RationalFunction;

use super::*;

#[test]
fn gradient_descent_attains_smoothness_bound_on_quadratic() {
    let proof = gradient_descent(q(3, 1), q(1, 2)).unwrap();
    assert_decomposition(
        &proof,
        [
            ("f_x", q(6, 1)),
            ("f_next", q(3, 2)),
            ("norm_g_squared", q(36, 1)),
        ],
        &[q(0, 1)],
    );
    let boundary = gradient_descent(q(3, 1), q(2, 3)).unwrap();
    assert_eq!(
        boundary.decomposition().0,
        &(Expr::symbol("f_x") - Expr::symbol("f_next"))
    );
}

#[test]
fn nesterov_potential_uses_both_convexity_comparisons() {
    let proof = nesterov_acceleration(q(2, 1), q(1, 2)).unwrap();
    // f(x)=x², x=3, z=1, u=0, y=2, x_next=0, z_next=-3.
    assert_decomposition(
        &proof,
        [
            ("f_x", q(9, 1)),
            ("f_y", q(4, 1)),
            ("f_next", q(0, 1)),
            ("f_u", q(0, 1)),
            ("g_dot_x_minus_y", q(4, 1)),
            ("g_dot_u_minus_y", q(-8, 1)),
            ("norm_g_squared", q(16, 1)),
            ("norm_z_minus_u_squared", q(1, 1)),
        ],
        &[q(0, 1), q(2, 1), q(8, 1)],
    );
    let initial = nesterov_acceleration(q(2, 1), q(1, 1)).unwrap();
    assert!(initial.decomposition().1[1].is_zero());
}

#[test]
fn mirror_descent_keeps_the_constrained_optimality_slack() {
    let proof = mirror_descent(q(1, 1), q(1, 2)).unwrap();
    // h(x)=x²/2, f(x)=x, feasible x>=0; x=1/4, x_next=0, u=1.
    assert_decomposition(
        &proof,
        [
            ("h_x", q(1, 32)),
            ("h_next", q(0, 1)),
            ("h_u", q(1, 2)),
            ("grad_h_x_dot_u_minus_x", q(3, 16)),
            ("grad_h_x_dot_next_minus_x", q(-1, 16)),
            ("grad_h_next_dot_u_minus_next", q(0, 1)),
            ("f_x", q(1, 4)),
            ("f_u", q(1, 1)),
            ("g_dot_u_minus_x", q(3, 4)),
            ("g_dot_next_minus_x", q(-1, 4)),
            ("norm_next_minus_x", q(1, 4)),
            ("dual_norm_g", q(1, 1)),
        ],
        &[q(0, 1), q(1, 4), q(0, 1), q(0, 1), q(1, 32)],
    );
}

#[test]
fn proximal_gradient_descent_checks_the_nonsmooth_subgradient_term() {
    let proof = proximal_gradient_descent(q(1, 1), q(1, 2)).unwrap();
    // f(x)=x²/2, h(x)=|x|, x=1/2 and prox step x_next=0.
    assert_decomposition(
        &proof,
        [
            ("f_x", q(1, 8)),
            ("f_next", q(0, 1)),
            ("h_x", q(1, 2)),
            ("h_next", q(0, 1)),
            ("g_dot_next_minus_x", q(-1, 4)),
            ("norm_next_minus_x_squared", q(1, 4)),
        ],
        &[q(0, 1), q(1, 4)],
    );
}

#[test]
fn heavy_ball_spectral_radius_is_not_an_iterate_norm_factor() {
    let proof = heavy_ball_quadratic(q(1, 1), q(9, 1)).unwrap();
    let (step, momentum) = proof.parameters();
    assert_eq!(step.as_rational(), Some(&q(1, 4)));
    assert_eq!(momentum.as_rational(), Some(&q(1, 4)));
    assert_eq!(proof.spectral_radius().as_rational(), Some(&q(1, 2)));
    let a = q(1, 1) + momentum.as_rational().unwrap() - step.as_rational().unwrap();
    let e_1 = &a * q(1, 1) - momentum.as_rational().unwrap() * q(0, 1);
    assert_eq!(e_1, q(1, 1));
    assert_eq!(a * e_1 - momentum.as_rational().unwrap(), q(3, 4));
}

#[test]
fn heavy_ball_handles_equal_bounds_and_exact_irrational_constants() {
    let equal = heavy_ball_quadratic(q(4, 1), q(4, 1)).unwrap();
    assert_eq!(equal.parameters().0.as_rational(), Some(&q(1, 4)));
    assert!(equal.parameters().1.is_zero());
    assert!(equal.spectral_radius().is_zero());

    let irrational = heavy_ball_quadratic(q(1, 1), q(2, 1)).unwrap();
    let root = Expr::pow_rational(Expr::integer(2), q(1, 2)).unwrap();
    let expected_sum = Expr::add([root.clone(), Expr::integer(1)]);
    assert_eq!(
        irrational.spectral_radius(),
        &Expr::mul([
            root - Expr::integer(1),
            Expr::pow(expected_sum, -1).unwrap()
        ])
    );
}

#[test]
fn local_sgd_matches_exhaustive_independent_two_worker_round() {
    let proof = local_sgd_quadratic(q(1, 1), q(1, 2), 2, 2).unwrap();
    let (mean, second) = proof.conditional_moments(Expr::integer(2), Expr::integer(1));
    let mut enumerated_mean = q(0, 1);
    let mut enumerated_second = q(0, 1);
    for outcome in 0..16 {
        let mut endpoints = [q(2, 1), q(2, 1)];
        for (worker, error) in endpoints.iter_mut().enumerate() {
            for step in 0..2 {
                let noise = if outcome & (1 << (worker * 2 + step)) == 0 {
                    q(-1, 1)
                } else {
                    q(1, 1)
                };
                *error = (&*error - noise) * q(1, 2);
            }
        }
        let average = endpoints.into_iter().sum::<BigRational>() / q(2, 1);
        enumerated_mean += &average / q(16, 1);
        enumerated_second += average.pow(2) / q(16, 1);
    }
    assert_eq!(mean.as_rational(), Some(&enumerated_mean));
    assert_eq!(second.as_rational(), Some(&enumerated_second));
    assert_eq!(enumerated_mean, q(1, 2));
    assert_eq!(enumerated_second, q(13, 32));
}

#[test]
fn local_sgd_preserves_the_signed_mean_gain_and_exact_cancellation() {
    let negative = local_sgd_quadratic(q(1, 1), q(3, 2), 1, 2).unwrap();
    let (mean, second) = negative.conditional_moments(Expr::integer(2), Expr::integer(1));
    assert_eq!(mean.as_rational(), Some(&q(-1, 1)));
    assert_eq!(second.as_rational(), Some(&q(17, 8)));

    let zero = local_sgd_quadratic(q(1, 1), q(1, 1), 3, 2).unwrap();
    let (mean, second) = zero.conditional_moments(Expr::integer(2), Expr::integer(1));
    assert!(mean.is_zero());
    assert_eq!(second.as_rational(), Some(&q(1, 2)));
}

#[test]
fn method_domains_reject_invalid_rational_and_round_parameters() {
    assert_eq!(
        gradient_descent(BigRational::new_raw(1.into(), 0.into()), q(1, 1)).unwrap_err(),
        MethodError::ZeroDenominator
    );
    assert!(gradient_descent(BigRational::new_raw((-2).into(), (-4).into()), q(1, 1)).is_ok());
    assert!(gradient_descent(q(1, 1), q(0, 1)).is_err());
    assert!(gradient_descent(q(1, 1), q(5, 2)).is_err());
    assert!(nesterov_acceleration(q(1, 1), q(5, 4)).is_err());
    assert!(mirror_descent(q(0, 1), q(1, 1)).is_err());
    assert!(proximal_gradient_descent(q(2, 1), q(3, 4)).is_err());
    assert!(heavy_ball_quadratic(q(3, 1), q(2, 1)).is_err());
    assert!(local_sgd_quadratic(q(1, 1), q(2, 1), 1, 1).is_err());
    assert!(local_sgd_quadratic(q(1, 1), q(1, 1), 0, 1).is_err());
    assert!(local_sgd_quadratic(q(1, 1), q(1, 1), 1, 0).is_err());
}

#[test]
#[should_panic(expected = "nonzero symbolic certificate residual")]
fn checker_rejects_an_incorrect_decomposition() {
    let _ = checked_descent(Expr::symbol("x"), [(q(1, 1), Expr::symbol("y"))]);
}

fn q(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

fn assert_decomposition<const N: usize>(
    proof: &DescentCertificate,
    values: [(&str, BigRational); N],
    expected_terms: &[BigRational],
) {
    let (decrease, terms) = proof.decomposition();
    let values = values
        .into_iter()
        .map(|(name, value)| (Symbol::new(name), value))
        .collect();
    let evaluate = |expr: &Expr| {
        RationalFunction::from_expr_algebraic(expr)
            .unwrap()
            .evaluate(&values)
            .unwrap()
    };
    let actual_terms: Vec<_> = terms.iter().map(evaluate).collect();
    assert_eq!(actual_terms, expected_terms);
    assert_eq!(evaluate(decrease), expected_terms.iter().sum());
}
