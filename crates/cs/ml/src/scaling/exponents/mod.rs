//! Width-exponent algebra for the Yang–Hu abc-parametrized MLP.
//!
//! This encodes [Tensor Programs IV](https://arxiv.org/abs/2011.14522),
//! Theorems 3.3–3.8 and Propositions 5.3 and 5.5. The model is a fixed-depth,
//! bias-free MLP with a fixed-dimensional real input, one scalar output, equal
//! hidden widths `n`, independent centered Gaussian weights, and tanh or the
//! paper’s σ-GELU for sufficiently small σ > 0. Each matrix is `W = n^-a w`
//! with raw parameter standard deviation `n^-b`; SGD updates the raw parameters
//! with learning rate `η n^-c`, a width-independent step multiplier `η`, and
//! a width-independent stream of single examples with loss continuously
//! differentiable in the prediction. Statements are for fixed training time as
//! `n → ∞`, not bounds uniform over time.
//!
//! Feature learning means a nonvanishing RMS coordinate change and a changing
//! feature kernel for **some** training routine, time and input(s), with a
//! nontrivial output limit. It does not imply useful features or such changes
//! on every data stream. The kernel regime may have a readout-only or a
//! body-only kernel; it need not have the canonical NTK coefficients. No
//! classification of transformers, ReLU networks, or other optimizers follows.
//!
//! Let `S = a_readout + b_readout` and `G = 2 a_readout + c`. Centered
//! initialization scales with the square root of fan-in, while a coherent SGD
//! contraction scales with the full fan-in. For hidden index `l`, set `f_l = 0`
//! at the input and `1` elsewhere. The two hidden-update decay tests are
//! `S + 2 a_l + c - f_l` and `G + 2 a_l + c - f_l`: the gradient can be
//! seeded either by initial readout weights or their updates. If `r` is the
//! minimum over these tests, the readout decay exponents are `S - 1/2` at
//! initialization, `G - 1` for the direct update and `S + r - 1` for the
//! feature-mediated update. The solver expands each lower bound on the minimum
//! into bounds on every term and searches the relevant equality faces.
//!
//! A width-only raw SGD rate `η n^-c_l` per matrix can be absorbed into the
//! common-exponent convention: replace `a_l` by `a_l + (c_l - c)/2` and `b_l`
//! by `b_l - (c_l - c)/2`. This preserves `a_l + b_l` (initialization) and
//! `2 a_l + c_l` (the effective step on `W_l`).

use std::num::NonZeroUsize;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use thiserror::Error;

mod constraints;

/// The exact exponents `a` and `b` of one weight matrix.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LayerExponents {
    pub multiplier: BigRational,
    pub initialization_std: BigRational,
}

/// The matrices are numbered from the input, with zero-based hidden indices.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WeightMatrix {
    Hidden(usize),
    Readout,
}

/// One exponent that can be pinned when solving or queried in the result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AbcExponent {
    Multiplier(WeightMatrix),
    InitializationStd(WeightMatrix),
    LearningRate,
}

/// A concrete rational parametrization in the common learning-rate convention.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AbcParameters {
    hidden: Vec<LayerExponents>,
    readout: LayerExponents,
    learning_rate: BigRational,
}

/// Signed decay exponents: zero denotes order one, positive vanishes, and
/// negative grows. Initialization exponents balance the stated input scales;
/// they do not propagate previous layers’ imbalance.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HiddenScales {
    pub initial_preactivation: BigRational,
    /// Direct contribution from this matrix’s change, not total feature motion.
    pub direct_update: BigRational,
}

/// Signed decay exponents for the two contributions to output motion and the
/// initial output RMS. The training orders apply under the stability conditions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReadoutScales {
    pub initial_rms: BigRational,
    pub direct_update: BigRational,
    pub feature_update: BigRational,
}

/// Exact stability tests and, for stable nontrivial models, the learning regime.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AbcAnalysis {
    hidden: Vec<HiddenScales>,
    readout: ReadoutScales,
}

/// Learning regime at fixed time under the module’s hypotheses.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AbcRegime {
    /// At least one required scale fails. A positive hidden initialization test
    /// denotes vanishing rather than explosion. Inspect the signed tests to tell.
    Unstable,
    /// The output change vanishes; no kernel/feature dichotomy is asserted.
    FrozenOutput,
    /// Nontrivial output evolution with nonvanishing feature learning.
    FeatureLearning,
    /// Nontrivial kernel-gradient descent with vanishing feature motion.
    Kernel,
}

/// Exact feasible regions, including unions of faces and strict inequalities.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AbcGoal {
    Stable,
    FrozenOutput,
    FeatureLearning,
    Kernel,
    /// Every matrix contributes directly at order one and both readout terms
    /// contribute at order one (the μP class, up to exponent reparametrization).
    MaximalUpdate,
}

/// Invalid model inputs or a bounded exact solver failure.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum AbcError {
    #[error("an abc MLP requires at least one hidden layer")]
    NoHiddenLayers,
    #[error("hidden layer {0} is outside the abc MLP")]
    HiddenLayer(usize),
    #[error("exponent {0:?} has a zero rational denominator")]
    InvalidRational(AbcExponent),
    #[error(transparent)]
    LinearProgram(#[from] symrs::math::LinearProgramError),
}

impl AbcParameters {
    /// Constructs a parametrization without requiring it to be stable.
    pub fn new(
        hidden: Vec<LayerExponents>,
        readout: LayerExponents,
        learning_rate: BigRational,
    ) -> Result<Self, AbcError> {
        if hidden.is_empty() {
            return Err(AbcError::NoHiddenLayers);
        }
        let hidden = hidden
            .into_iter()
            .enumerate()
            .map(|(index, layer)| layer.normalized(WeightMatrix::Hidden(index)))
            .collect::<Result<_, _>>()?;
        let readout = readout.normalized(WeightMatrix::Readout)?;
        let learning_rate = normalize(AbcExponent::LearningRate, &learning_rate)?;
        Ok(Self {
            hidden,
            readout,
            learning_rate,
        })
    }

    pub fn hidden_depth(&self) -> NonZeroUsize {
        NonZeroUsize::new(self.hidden.len()).expect("abc MLP has hidden layers")
    }

    pub fn exponent(&self, exponent: AbcExponent) -> Option<&BigRational> {
        let weight = |matrix| match matrix {
            WeightMatrix::Hidden(index) => self.hidden.get(index),
            WeightMatrix::Readout => Some(&self.readout),
        };
        match exponent {
            AbcExponent::Multiplier(matrix) => Some(&weight(matrix)?.multiplier),
            AbcExponent::InitializationStd(matrix) => Some(&weight(matrix)?.initialization_std),
            AbcExponent::LearningRate => Some(&self.learning_rate),
        }
    }

    pub fn analyze(&self) -> AbcAnalysis {
        constraints::analyze(self)
    }
}

impl AbcAnalysis {
    pub fn regime(&self) -> AbcRegime {
        if self.hidden.iter().any(|layer| {
            !layer.initial_preactivation.is_zero() || layer.direct_update.is_negative()
        }) || self.readout.initial_rms.is_negative()
            || self.readout.direct_update.is_negative()
            || self.readout.feature_update.is_negative()
        {
            AbcRegime::Unstable
        } else if self.readout.direct_update.is_positive()
            && self.readout.feature_update.is_positive()
        {
            AbcRegime::FrozenOutput
        } else if self
            .hidden
            .iter()
            .any(|layer| layer.direct_update.is_zero())
        {
            AbcRegime::FeatureLearning
        } else {
            AbcRegime::Kernel
        }
    }

    pub fn is_maximal_update(&self) -> bool {
        self.regime() == AbcRegime::FeatureLearning
            && self
                .hidden
                .iter()
                .all(|layer| layer.direct_update.is_zero())
            && self.readout.direct_update.is_zero()
            && self.readout.feature_update.is_zero()
    }

    pub fn hidden(&self) -> &[HiddenScales] {
        &self.hidden
    }

    pub fn readout(&self) -> &ReadoutScales {
        &self.readout
    }
}

/// Synthesizes one exact rational solution for `goal` subject to equality pins.
/// Duplicate pins are interpreted conjunctively. `Ok(None)` proves that no
/// rational solution exists; exhaustion of a solver bound returns an error.
/// No optimization of the unconstrained exponents or uniqueness is implied.
pub fn solve_abc(
    hidden_depth: NonZeroUsize,
    goal: AbcGoal,
    pins: &[(AbcExponent, BigRational)],
    limits: symrs::math::LinearProgramLimits,
) -> Result<Option<AbcParameters>, AbcError> {
    constraints::solve(hidden_depth, goal, pins, limits)
}

impl LayerExponents {
    fn normalized(self, matrix: WeightMatrix) -> Result<Self, AbcError> {
        Ok(Self {
            multiplier: normalize(AbcExponent::Multiplier(matrix), &self.multiplier)?,
            initialization_std: normalize(
                AbcExponent::InitializationStd(matrix),
                &self.initialization_std,
            )?,
        })
    }
}

fn normalize(exponent: AbcExponent, value: &BigRational) -> Result<BigRational, AbcError> {
    if value.denom().is_zero() {
        return Err(AbcError::InvalidRational(exponent));
    }
    Ok(BigRational::new(
        value.numer().clone(),
        value.denom().clone(),
    ))
}

#[cfg(test)]
mod tests {
    use num_traits::Zero;
    use symrs::math::{LinearProgramError, LinearProgramLimits, LinearProgramResource};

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
}
