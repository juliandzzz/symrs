use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::Expr;

use super::pep::{
    FixedStepMethod, LastIterateMeasure, MAX_PEP_STEPS, PepError, PepSdp, PepUpperBound,
};
use super::{ParameterError, SmoothClass};

#[test]
fn sharp_gradient_distance_is_attained_at_both_spectral_endpoints() {
    let class = SmoothClass::new(rat(1, 1), rat(3, 1)).unwrap();
    assert_eq!(
        class.optimal_gradient_distance_step(),
        (rat(1, 2), rat(1, 2))
    );
    assert_eq!(
        class.gradient_distance_factor(&rat(1, 4)).unwrap(),
        rat(3, 4)
    );
    assert_eq!(
        class.gradient_distance_factor(&rat(3, 4)).unwrap(),
        rat(5, 4)
    );
    assert_eq!(
        class.gradient_distance_factor(&rat(-1, 1)),
        Err(ParameterError::Step)
    );
    let (sdp, proof) = PepSdp::optimal_gradient_distance(&class, 3, rat(4, 1)).unwrap();
    assert_eq!(proof.bound(), &rat(1, 16));
    assert!(sdp.verify_upper_bound(&proof).unwrap());
    for curvature in [rat(1, 1), rat(3, 1)] {
        let (gram, values) = quadratic_witness(&curvature, &rat(1, 2), rat(2, 1), 3);
        assert_eq!(
            sdp.evaluate_feasible(&gram, &values).unwrap().as_ref(),
            Some(proof.bound())
        );
    }
}

#[test]
fn distance_certificate_covers_flat_and_single_curvature_classes_and_zero_steps() {
    for (mu, steps, expected) in [(0, 3, 1), (3, 3, 0), (3, 0, 1)] {
        let class = SmoothClass::new(rat(mu, 1), rat(3, 1)).unwrap();
        let (sdp, proof) = PepSdp::optimal_gradient_distance(&class, steps, rat(1, 1)).unwrap();
        assert!(sdp.verify_upper_bound(&proof).unwrap());
        assert_eq!(proof.bound(), &rat(expected, 1));
        let step = class.optimal_gradient_distance_step().0;
        let (gram, values) = quadratic_witness(&rat(mu, 1), &step, rat(1, 1), steps);
        assert_eq!(
            sdp.evaluate_feasible(&gram, &values).unwrap().as_ref(),
            Some(proof.bound())
        );
    }
}

#[test]
fn exact_objective_certificate_has_a_huber_witness() {
    let l = rat(5, 2);
    let radius = rat(3, 2);
    for steps in [0, 1, 3, 15] {
        let (sdp, proof) =
            PepSdp::smooth_convex_gradient_objective(l.clone(), steps, radius.pow(2)).unwrap();
        assert!(sdp.verify_upper_bound(&proof).unwrap());
        let threshold = &radius / rat(2 * steps + 1, 1);
        let gradient = &l * &threshold;
        let values = (0..=steps)
            .map(|i| {
                let point = &radius - rat(i, 1) * &threshold;
                &gradient * (point - &threshold * rat(1, 2))
            })
            .collect::<Vec<_>>();
        let basis = std::iter::once(radius.clone())
            .chain(std::iter::repeat_n(gradient, steps + 1))
            .collect::<Vec<_>>();
        assert_eq!(
            proof.bound(),
            &(&l * radius.pow(2) / rat(2 * (2 * steps + 1), 1))
        );
        assert_eq!(
            sdp.evaluate_feasible(&rank_one_gram(&basis), &values)
                .unwrap()
                .as_ref(),
            Some(proof.bound())
        );
    }
}

#[test]
fn short_fixed_steps_have_sharp_exact_objective_certificates() {
    let (sdp, proof) =
        PepSdp::smooth_convex_gradient_objective_with_step(rat(1, 1), 2, rat(1, 1), rat(1, 2))
            .unwrap();
    assert_eq!(proof.bound(), &rat(1, 6));
    assert!(sdp.verify_upper_bound(&proof).unwrap());
    let basis = [rat(1, 1), rat(1, 3), rat(1, 3), rat(1, 3)];
    let values = [rat(5, 18), rat(2, 9), rat(1, 6)];
    assert_eq!(
        sdp.evaluate_feasible(&rank_one_gram(&basis), &values)
            .unwrap()
            .as_ref(),
        Some(proof.bound())
    );

    for step in [rat(1, 100), rat(2, 15), rat(2, 5)] {
        let (sdp, proof) =
            PepSdp::smooth_convex_gradient_objective_with_step(rat(5, 2), 5, rat(7, 3), step)
                .unwrap();
        assert!(sdp.verify_upper_bound(&proof).unwrap());
    }
    for invalid in [
        rat(0, 1),
        rat(-1, 2),
        rat(3, 2),
        BigRational::new_raw(1.into(), 0.into()),
    ] {
        assert!(matches!(
            PepSdp::smooth_convex_gradient_objective_with_step(rat(1, 1), 2, rat(1, 1), invalid),
            Err(PepError::ObjectiveStep)
        ));
    }
}

#[test]
fn minimax_one_step_objective_has_both_huber_and_quadratic_witnesses() {
    let l = rat(5, 2);
    let (step, sdp, proof) =
        PepSdp::optimal_one_step_gradient_objective(l.clone(), rat(1, 1)).unwrap();
    assert_eq!(step, rat(3, 5));
    assert_eq!(proof.bound(), &rat(5, 16));
    assert!(sdp.verify_upper_bound(&proof).unwrap());
    let (quadratic, values) = quadratic_witness(&l, &step, rat(1, 1), 1);
    assert_eq!(
        sdp.evaluate_feasible(&quadratic, &values).unwrap().as_ref(),
        Some(proof.bound())
    );
    let gradient = &l * rat(1, 4);
    let huber = rank_one_gram(&[rat(1, 1), gradient.clone(), gradient]);
    let values = [&l * rat(7, 32), &l * rat(1, 8)];
    assert_eq!(
        sdp.evaluate_feasible(&huber, &values).unwrap().as_ref(),
        Some(proof.bound())
    );
}

#[test]
fn certificates_distinguish_malformed_negative_and_indefinite_candidates() {
    let class = SmoothClass::new(rat(0, 1), rat(1, 1)).unwrap();
    let sdp = PepSdp::from_fixed_steps(&class, &[], rat(1, 1), LastIterateMeasure::SquaredDistance)
        .unwrap();
    assert!(
        sdp.verify_upper_bound(&PepUpperBound::new(
            rat(2, 1),
            vec![rat(2, 1), rat(0, 1), rat(0, 1)]
        ))
        .unwrap()
    );
    assert!(
        !sdp.verify_upper_bound(&PepUpperBound::new(
            rat(1, 1),
            vec![rat(1, 2), rat(0, 1), rat(0, 1)]
        ))
        .unwrap()
    );
    assert!(
        !sdp.verify_upper_bound(&PepUpperBound::new(
            rat(1, 1),
            vec![rat(-1, 1), rat(0, 1), rat(0, 1)]
        ))
        .unwrap()
    );
    assert!(matches!(
        sdp.verify_upper_bound(&PepUpperBound::new(rat(1, 1), vec![])),
        Err(PepError::UpperBound)
    ));

    let indefinite = vec![vec![rat(1, 1), rat(1, 1)], vec![rat(1, 1), rat(0, 1)]];
    assert_eq!(
        sdp.evaluate_feasible(&indefinite, &[rat(0, 1)]).unwrap(),
        None
    );
    let asymmetric = vec![vec![rat(1, 1), rat(1, 1)], vec![rat(0, 1), rat(1, 1)]];
    assert_eq!(
        sdp.evaluate_feasible(&asymmetric, &[rat(0, 1)]).unwrap(),
        None
    );
    assert_eq!(
        sdp.evaluate_feasible(&rank_one_gram(&[rat(1, 1), rat(0, 1)]), &[rat(1, 1)])
            .unwrap(),
        None
    );
    assert!(matches!(
        sdp.evaluate_feasible(&[], &[]),
        Err(PepError::Witness)
    ));
}

#[test]
fn symbolically_encodes_the_named_momentum_updates_and_gram_symmetry() {
    let class = SmoothClass::new(rat(0, 1), rat(3, 1)).unwrap();
    let cases = [
        (
            FixedStepMethod::HeavyBall {
                step: rat(1, 2),
                momentum: rat(1, 2),
            },
            vec![vec![rat(1, 2)], vec![rat(3, 4), rat(1, 2)]],
        ),
        (
            FixedStepMethod::Nesterov {
                step: rat(1, 2),
                momentum: rat(1, 2),
            },
            vec![vec![rat(3, 4)], vec![rat(7, 8), rat(3, 4)]],
        ),
    ];
    for (method, coefficients) in cases {
        let measure = LastIterateMeasure::SquaredDistance;
        let sdp = PepSdp::for_method(&class, &method, 2, rat(1, 1), measure).unwrap();
        let explicit = PepSdp::from_fixed_steps(&class, &coefficients, rat(1, 1), measure).unwrap();
        assert_eq!(sdp.inequalities(), explicit.inequalities());
        assert_eq!(sdp.inequalities().len(), 1 + 4 * 3);
        assert_eq!(
            sdp.objective().expression(),
            explicit.objective().expression()
        );
        let gram = sdp.symbolic_gram().unwrap();
        assert_eq!(gram.shape(), (4, 4));
        assert_eq!(gram.entry(0, 2).unwrap(), Expr::symbol("pep_g_0_2"));
        assert_eq!(gram.entry(2, 0).unwrap(), gram.entry(0, 2).unwrap());
    }
}

#[test]
fn rejects_invalid_parameters_horizon_and_lift_dimensions() {
    assert_eq!(
        SmoothClass::new(rat(2, 1), rat(1, 1)),
        Err(ParameterError::SmoothClass)
    );
    assert_eq!(
        SmoothClass::new(rat(0, 1), rat(0, 1)),
        Err(ParameterError::SmoothClass)
    );
    let class = SmoothClass::new(rat(0, 1), rat(1, 1)).unwrap();
    let method = FixedStepMethod::GradientDescent {
        step: BigRational::one(),
    };
    let measure = LastIterateMeasure::SquaredGradient;
    assert!(matches!(
        PepSdp::for_method(&class, &method, MAX_PEP_STEPS + 1, rat(1, 1), measure),
        Err(PepError::Horizon)
    ));
    assert!(matches!(
        PepSdp::from_fixed_steps(&class, &[vec![]], rat(1, 1), measure),
        Err(PepError::StepCoefficients)
    ));
    assert!(matches!(
        PepSdp::from_fixed_steps(&class, &[], rat(-1, 1), measure),
        Err(PepError::Radius)
    ));
    let sdp = PepSdp::for_method(&class, &method, 2, BigRational::zero(), measure).unwrap();
    assert_eq!(sdp.objective().expression(), Expr::symbol("pep_g_3_3"));
}

fn rat(n: impl Into<num_bigint::BigInt>, d: impl Into<num_bigint::BigInt>) -> BigRational {
    BigRational::new(n.into(), d.into())
}

fn rank_one_gram(basis: &[BigRational]) -> Vec<Vec<BigRational>> {
    basis
        .iter()
        .map(|left| basis.iter().map(|right| left * right).collect())
        .collect()
}

fn quadratic_witness(
    curvature: &BigRational,
    step: &BigRational,
    first: BigRational,
    steps: usize,
) -> (Vec<Vec<BigRational>>, Vec<BigRational>) {
    let mut basis = vec![first.clone()];
    let mut values = Vec::new();
    let mut point = first;
    for _ in 0..=steps {
        let gradient = curvature * &point;
        values.push(&gradient * &point * rat(1, 2));
        point -= step * &gradient;
        basis.push(gradient);
    }
    (rank_one_gram(&basis), values)
}
