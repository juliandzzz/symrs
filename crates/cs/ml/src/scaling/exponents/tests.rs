use num_traits::Zero;
use symrs::{LinearProgramError, LinearProgramLimits, LinearProgramResource};

use super::*;

#[test]
fn published_mup_and_ntk_coefficients_have_distinct_exact_regimes() {
    let mup = AbcParameters::new(
        vec![layer((-1, 2), (1, 2)), layer((0, 1), (1, 2))],
        layer((1, 2), (1, 2)),
        BigRational::zero(),
    )
    .unwrap()
    .analyze();
    assert_eq!(mup.regime(), AbcRegime::FeatureLearning);
    assert!(mup.is_maximal_update());
    assert!(
        mup.hidden()
            .iter()
            .all(|l| l.initial_preactivation.is_zero() && l.direct_update.is_zero())
    );
    assert_eq!(
        mup.readout(),
        &ReadoutScales {
            initial_rms: q(1, 2),
            direct_update: q(0, 1),
            feature_update: q(0, 1),
        }
    );

    let ntk = AbcParameters::new(
        vec![layer((0, 1), (0, 1)), layer((1, 2), (0, 1))],
        layer((1, 2), (0, 1)),
        BigRational::zero(),
    )
    .unwrap()
    .analyze();
    assert_eq!(ntk.regime(), AbcRegime::Kernel);
    assert_eq!(ntk.hidden()[0].direct_update, q(1, 2));
    assert_eq!(ntk.hidden()[1].direct_update, q(1, 2));
    assert_eq!(ntk.readout().initial_rms, q(0, 1));
    assert!(!ntk.is_maximal_update());
}

#[test]
fn growth_vanishing_initialization_and_frozen_output_are_distinct() {
    let hidden = vec![layer((0, 1), (0, 1)), layer((0, 1), (1, 2))];
    let standard = AbcParameters::new(hidden.clone(), layer((0, 1), (1, 2)), q(0, 1))
        .unwrap()
        .analyze();
    assert_eq!(standard.regime(), AbcRegime::Unstable);
    assert_eq!(standard.hidden()[1].direct_update, q(-1, 1));
    assert_eq!(standard.readout().direct_update, q(-1, 1));
    let readout = layer((1, 1), (1, 1));
    let frozen = AbcParameters::new(hidden, readout.clone(), q(0, 1))
        .unwrap()
        .analyze();
    assert_eq!(frozen.regime(), AbcRegime::FrozenOutput);
    let unfed = AbcParameters::new(vec![layer((0, 1), (1, 3))], readout, q(0, 1))
        .unwrap()
        .analyze();
    assert_eq!(unfed.regime(), AbcRegime::Unstable);
    assert_eq!(unfed.hidden()[0].initial_preactivation, q(1, 3));
}

#[test]
fn synthesis_recovers_maximal_update_and_respects_the_lr_gauge() {
    use AbcExponent::{InitializationStd, LearningRate, Multiplier};
    use WeightMatrix::{Hidden, Readout};

    let pins = [(LearningRate, q(3, 5))];
    let params = solve_abc(
        depth(3),
        AbcGoal::MaximalUpdate,
        &pins,
        LinearProgramLimits::default(),
    )
    .unwrap()
    .unwrap();
    for (matrix, a, b) in [
        (Hidden(0), q(-4, 5), q(4, 5)),
        (Hidden(1), q(-3, 10), q(4, 5)),
        (Hidden(2), q(-3, 10), q(4, 5)),
        (Readout, q(1, 5), q(4, 5)),
    ] {
        assert_eq!(params.exponent(Multiplier(matrix)), Some(&a));
        assert_eq!(params.exponent(InitializationStd(matrix)), Some(&b));
    }
    assert_eq!(params.exponent(LearningRate), Some(&q(3, 5)));
    assert!(params.analyze().is_maximal_update());
}

#[test]
fn synthesis_covers_both_feature_learning_faces_and_readout_dominance() {
    use AbcExponent::{InitializationStd, LearningRate, Multiplier};
    use WeightMatrix::{Hidden, Readout};

    for (a, b, direct, mediated) in [
        (q(1, 2), q(3, 2), q(0, 1), q(1, 1)),
        (q(1, 1), q(0, 1), q(1, 1), q(0, 1)),
    ] {
        let pins = [
            (LearningRate, q(0, 1)),
            (Multiplier(Hidden(0)), q(-1, 2)),
            (Multiplier(Readout), a),
            (InitializationStd(Readout), b),
        ];
        let goal = |g| solve_abc(depth(1), g, &pins, LinearProgramLimits::default()).unwrap();
        let analysis = goal(AbcGoal::FeatureLearning).unwrap().analyze();
        assert_eq!(analysis.regime(), AbcRegime::FeatureLearning);
        assert_eq!(analysis.hidden()[0].direct_update, q(0, 1));
        assert_eq!(analysis.readout().direct_update, direct);
        assert_eq!(analysis.readout().feature_update, mediated);
        assert!(goal(AbcGoal::Kernel).is_none());
        assert!(goal(AbcGoal::MaximalUpdate).is_none());
        assert!(goal(AbcGoal::FrozenOutput).is_none());
    }
}

#[test]
fn strict_kernel_margin_can_be_arbitrarily_small_and_feature_mediated() {
    use AbcExponent::{InitializationStd, LearningRate, Multiplier};
    use WeightMatrix::{Hidden, Readout};

    let pins = [
        (LearningRate, q(0, 1)),
        (Multiplier(Hidden(0)), q(-511, 1024)),
        (Multiplier(Readout), q(1, 1)),
        (InitializationStd(Readout), q(-1, 1024)),
    ];
    let goal = |g| solve_abc(depth(1), g, &pins, LinearProgramLimits::default()).unwrap();
    let analysis = goal(AbcGoal::Kernel).unwrap().analyze();
    assert_eq!(analysis.regime(), AbcRegime::Kernel);
    assert_eq!(analysis.hidden()[0].direct_update, q(1, 1024));
    assert_eq!(analysis.readout().direct_update, q(1, 1));
    assert_eq!(analysis.readout().feature_update, q(0, 1));
    assert!(goal(AbcGoal::FeatureLearning).is_none());
}

#[test]
fn frozen_output_is_stable_even_when_the_hidden_order_is_zero() {
    use AbcExponent::{InitializationStd, LearningRate, Multiplier};
    use WeightMatrix::{Hidden, Readout};

    let pins = [
        (LearningRate, q(0, 1)),
        (Multiplier(Hidden(0)), q(-1, 1)),
        (Multiplier(Readout), q(1, 1)),
        (InitializationStd(Readout), q(1, 1)),
    ];
    let goal = |g| solve_abc(depth(1), g, &pins, LinearProgramLimits::default()).unwrap();
    let analysis = goal(AbcGoal::FrozenOutput).unwrap().analyze();
    assert_eq!(analysis.regime(), AbcRegime::FrozenOutput);
    assert_eq!(analysis.hidden()[0].direct_update, q(0, 1));
    assert!(goal(AbcGoal::Stable).is_some());
    assert!(goal(AbcGoal::FeatureLearning).is_none());
}

#[test]
fn bad_pins_resource_exhaustion_and_infeasibility_are_distinguished() {
    use AbcExponent::{LearningRate, Multiplier};
    use WeightMatrix::Hidden;

    let goal = |pins: &[(AbcExponent, BigRational)]| {
        solve_abc(
            depth(1),
            AbcGoal::Stable,
            pins,
            LinearProgramLimits::default(),
        )
    };
    assert!(matches!(
        goal(&[(Multiplier(Hidden(1)), q(0, 1))]),
        Err(AbcError::HiddenLayer(1))
    ));
    assert!(
        goal(&[(LearningRate, q(0, 1)), (LearningRate, q(1, 1))])
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        AbcParameters::new(Vec::new(), layer((0, 1), (0, 1)), q(0, 1)),
        Err(AbcError::NoHiddenLayers)
    ));
    let limits = LinearProgramLimits {
        max_variables: 1,
        ..LinearProgramLimits::default()
    };
    assert!(matches!(
        solve_abc(depth(1), AbcGoal::Stable, &[], limits),
        Err(AbcError::LinearProgram(LinearProgramError::ResourceLimit {
            resource: LinearProgramResource::Variables,
            ..
        }))
    ));
}

#[test]
fn invalid_raw_ratios_are_rejected_before_arithmetic() {
    use AbcExponent::LearningRate;

    let invalid = BigRational::new_raw(1.into(), 0.into());
    assert!(matches!(
        AbcParameters::new(
            vec![layer((0, 1), (0, 1))],
            layer((1, 2), (0, 1)),
            invalid.clone()
        ),
        Err(AbcError::InvalidRational(LearningRate))
    ));
    assert!(matches!(
        solve_abc(
            depth(1),
            AbcGoal::Stable,
            &[(LearningRate, invalid)],
            LinearProgramLimits::default()
        ),
        Err(AbcError::InvalidRational(LearningRate))
    ));
    let pins = [(LearningRate, BigRational::new_raw(4.into(), (-6).into()))];
    let model = solve_abc(
        depth(1),
        AbcGoal::MaximalUpdate,
        &pins,
        LinearProgramLimits::default(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(model.exponent(LearningRate), Some(&q(-2, 3)));
}

fn layer(a: (i32, i32), b: (i32, i32)) -> LayerExponents {
    LayerExponents {
        multiplier: q(a.0, a.1),
        initialization_std: q(b.0, b.1),
    }
}

fn depth(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn q(n: i32, d: i32) -> BigRational {
    BigRational::new(n.into(), d.into())
}
