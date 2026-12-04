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
    LinearProgram(#[from] symrs::LinearProgramError),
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
    limits: symrs::LinearProgramLimits,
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
mod tests;
