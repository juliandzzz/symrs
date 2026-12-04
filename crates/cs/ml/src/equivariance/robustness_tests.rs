use num_bigint::BigInt;
use symrs::math::real_geometry::CadLimits;
use symrs_verify::{SmtBackend, SmtLimits};

use super::*;

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn z(value: i64) -> BigRational {
    q(value, 1)
}

fn unary(activation: Activation) -> Network {
    Network::new(vec![
        Layer::new(vec![vec![z(3)]], vec![z(-1)], activation).unwrap(),
    ])
    .unwrap()
}

fn halfspace<const N: usize>(coefficients: [i64; N], bound: BigRational) -> Halfspace {
    Halfspace::new(coefficients.into_iter().map(z).collect(), bound).unwrap()
}

fn exact_rational(value: BigRational) -> RealAlgebraic {
    RealAlgebraic::from_rational(value).unwrap()
}

#[test]
fn interval_uses_signed_coefficients_and_nonnegative_relu_ranges() {
    let network = Network::new(vec![
        Layer::new(
            vec![vec![q(-3, 2), z(1)], vec![z(0), z(-1)]],
            vec![q(1, 2), z(0)],
            Activation::Relu,
        )
        .unwrap(),
    ])
    .unwrap();
    let input = [
        Interval::new(z(-1), z(2)).unwrap(),
        Interval::new(z(-1), q(1, 2)).unwrap(),
    ];
    let property = Halfspace::new(vec![z(2), q(-1, 2)], z(5)).unwrap();

    assert_eq!(
        network.evaluate(&[z(-1), q(1, 2)]).unwrap(),
        [q(5, 2), z(0)]
    );
    let BoundOutcome::Certified(range) = network.certify_box(&input, &property).unwrap() else {
        panic!("the inclusive upper endpoint should be certified");
    };
    assert_eq!(range.endpoints(), (&q(-1, 2), &z(5)));
}

#[test]
fn lipschitz_composes_induced_norms_and_uses_the_exact_center_value() {
    let hidden = Layer::new(
        vec![vec![z(-2), z(1)], vec![q(1, 2), z(0)]],
        vec![z(3), z(0)],
        Activation::Relu,
    )
    .unwrap();
    let output = Layer::new(vec![vec![q(-1, 2), z(1)]], vec![z(2)], Activation::Identity).unwrap();
    let network = Network::new(vec![hidden, output]).unwrap();
    let center = [z(1), z(1)];
    let enclosure = Interval::new(z(-6), z(0)).unwrap();

    assert_eq!(network.evaluate(&center).unwrap(), [q(3, 2)]);
    assert_eq!(
        network
            .certify_l_infinity_ball(&center, q(1, 3), &halfspace([-2], z(0)))
            .unwrap(),
        BoundOutcome::Certified(enclosure.clone())
    );
    assert_eq!(
        network
            .certify_l_infinity_ball(&center, q(1, 3), &halfspace([-2], z(-1)))
            .unwrap(),
        BoundOutcome::Unknown(enclosure)
    );
    assert_eq!(
        network
            .certify_l_infinity_ball(&center, z(0), &halfspace([-2], z(-3)))
            .unwrap(),
        BoundOutcome::Certified(Interval::new(z(-3), z(-3)).unwrap())
    );
}

#[test]
fn exact_search_recovers_dependencies_lost_by_intervals() {
    let layer = Layer::new(
        vec![vec![z(1)], vec![z(1)]],
        vec![z(0), z(0)],
        Activation::Relu,
    )
    .unwrap();
    let network = Network::new(vec![layer]).unwrap();
    let property = halfspace([1, -1], z(0));
    let input = [Interval::new(z(-1), z(1)).unwrap()];
    let domain = [halfspace([1], z(1)), halfspace([-1], z(1))];

    assert_eq!(
        network.certify_box(&input, &property).unwrap(),
        BoundOutcome::Unknown(Interval::new(z(-1), z(1)).unwrap())
    );
    assert!(matches!(
        network
            .verify_polytope(&domain, &property, &SmtSolver::default())
            .unwrap(),
        ExactOutcome::Certified
    ));
}

#[test]
fn exact_search_preserves_strict_violation_and_closed_input_faces() {
    let hidden = Layer::new(vec![vec![z(3)]], vec![z(-1)], Activation::Relu).unwrap();
    let output = Layer::new(vec![vec![q(-1, 2)]], vec![z(1)], Activation::Identity).unwrap();
    let network = Network::new(vec![hidden, output]).unwrap();
    let solver = SmtSolver::default();
    let domain = [halfspace([1], q(1, 2)), halfspace([-1], q(-1, 2))];
    let ExactOutcome::Counterexample(point) = network
        .verify_polytope(&domain, &halfspace([-2], z(-2)), &solver)
        .unwrap()
    else {
        panic!("the point on both closed faces strictly violates the bound");
    };
    assert_eq!(point.len(), 1);
    assert!(point[0].equals(&exact_rational(q(1, 2))).unwrap());
    assert!(matches!(
        network
            .verify_polytope(&domain, &halfspace([-2], q(-3, 2)), &solver)
            .unwrap(),
        ExactOutcome::Certified
    ));

    let kink = [halfspace([1], q(1, 3)), halfspace([-1], q(-1, 3))];
    assert!(matches!(
        network
            .verify_polytope(&kink, &halfspace([-2], z(-2)), &solver)
            .unwrap(),
        ExactOutcome::Certified
    ));
}

#[test]
fn nlsat_finds_a_counterexample_on_the_inactive_relu_branch() {
    let network = unary(Activation::Relu);
    let domain = [halfspace([1], z(-1)), halfspace([-1], z(1))];
    let solver = SmtSolver::default().with_backend(SmtBackend::Nlsat);
    let ExactOutcome::Counterexample(point) = network
        .verify_polytope(&domain, &halfspace([-1], z(-1)), &solver)
        .unwrap()
    else {
        panic!("the inactive ReLU returns zero, strictly above the bound of negative one");
    };
    assert_eq!(point.len(), 1);
    assert!(point[0].equals(&exact_rational(z(-1))).unwrap());
}

#[test]
fn infeasible_domain_is_vacuously_certified() {
    let domain = [halfspace([1], z(0)), halfspace([-1], z(-1))];
    let result = unary(Activation::Relu)
        .verify_polytope(&domain, &halfspace([1], z(-1)), &SmtSolver::default())
        .unwrap();
    assert!(matches!(result, ExactOutcome::Certified));
}

#[test]
fn exact_point_completes_only_unconstrained_input_coordinates() {
    let layer = Layer::new(vec![vec![z(1), z(0)]], vec![z(0)], Activation::Identity).unwrap();
    let network = Network::new(vec![layer]).unwrap();
    let domain = [halfspace([1, 0], q(1, 2)), halfspace([-1, 0], q(-1, 2))];
    let ExactOutcome::Counterexample(point) = network
        .verify_polytope(&domain, &halfspace([1], z(0)), &SmtSolver::default())
        .unwrap()
    else {
        panic!("the unbounded domain contains a violating point");
    };
    assert_eq!(point.len(), 2);
    assert!(point[0].equals(&exact_rational(q(1, 2))).unwrap());
    assert!(point[1].equals(&exact_rational(z(0))).unwrap());
}

#[test]
fn solver_budget_exhaustion_remains_unknown() {
    let solver = SmtSolver::new(SmtLimits::new(0, 0, CadLimits::default()));
    let result = unary(Activation::Relu)
        .verify_polytope(&[], &halfspace([1], z(0)), &solver)
        .unwrap();
    assert!(matches!(
        result,
        ExactOutcome::Unknown(SmtUnknown::FormulaSize)
    ));
}

#[test]
fn rejects_invalid_dimensions_and_bounds_at_public_boundaries() {
    let activation = Activation::Identity;
    assert!(matches!(
        Network::new(vec![]),
        Err(RobustnessError::EmptyNetwork)
    ));
    assert!(matches!(
        Layer::new(vec![], vec![], activation),
        Err(RobustnessError::EmptyLayer)
    ));
    assert!(matches!(
        Layer::new(vec![vec![]], vec![z(0)], activation),
        Err(RobustnessError::EmptyLayer)
    ));
    assert!(matches!(
        Layer::new(vec![vec![z(0)]], vec![], activation),
        Err(RobustnessError::Dimension {
            context: "bias vector",
            ..
        })
    ));
    assert!(matches!(
        Layer::new(vec![vec![z(0)], vec![]], vec![z(0), z(0)], activation),
        Err(RobustnessError::Dimension {
            context: "weight row",
            ..
        })
    ));
    let wide = Layer::new(vec![vec![z(0), z(0)]], vec![z(0)], activation).unwrap();
    let narrow = Layer::new(vec![vec![z(0)]], vec![z(0)], activation).unwrap();
    let network = unary(activation);
    assert!(matches!(
        Network::new(vec![narrow, wide]),
        Err(RobustnessError::Dimension {
            context: "layer input",
            ..
        })
    ));
    assert!(matches!(
        network.evaluate(&[]),
        Err(RobustnessError::Dimension {
            context: "network input",
            ..
        })
    ));
    assert!(matches!(
        network.certify_box(&[], &halfspace([1], z(0))),
        Err(RobustnessError::Dimension {
            context: "input box",
            ..
        })
    ));
    assert!(matches!(
        network.verify_polytope(&[], &halfspace([], z(0)), &SmtSolver::default()),
        Err(RobustnessError::Dimension {
            context: "output property",
            ..
        })
    ));
    assert!(matches!(
        network.verify_polytope(
            &[halfspace([], z(0))],
            &halfspace([1], z(0)),
            &SmtSolver::default()
        ),
        Err(RobustnessError::Dimension {
            context: "input halfspace",
            ..
        })
    ));
    assert_eq!(
        Interval::new(z(1), z(-1)),
        Err(RobustnessError::InvertedInterval)
    );
    assert_eq!(
        network.certify_l_infinity_ball(&[z(0)], z(-1), &halfspace([1], z(0))),
        Err(RobustnessError::NegativeRadius)
    );
}

#[test]
fn raw_ratios_are_checked_and_normalized_before_arithmetic() {
    let invalid = BigRational::new_raw(1.into(), BigInt::ZERO);
    let raw_half = BigRational::new_raw((-2).into(), (-4).into());
    let network = unary(Activation::Identity);
    assert_eq!(
        network.evaluate(std::slice::from_ref(&raw_half)).unwrap(),
        [q(1, 2)]
    );
    assert_eq!(
        Interval::new(raw_half, q(3, 4)).unwrap().endpoints(),
        (&q(1, 2), &q(3, 4))
    );
    assert!(matches!(
        Halfspace::new(vec![invalid.clone()], z(0)),
        Err(RobustnessError::ZeroDenominator)
    ));
    assert_eq!(
        Interval::new(z(0), invalid.clone()),
        Err(RobustnessError::ZeroDenominator)
    );
    assert_eq!(
        network.evaluate(std::slice::from_ref(&invalid)),
        Err(RobustnessError::ZeroDenominator)
    );
    assert_eq!(
        network.certify_l_infinity_ball(&[z(0)], invalid, &halfspace([1], z(0))),
        Err(RobustnessError::ZeroDenominator)
    );
}
