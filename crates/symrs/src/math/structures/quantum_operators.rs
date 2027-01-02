//! Bounded exact bosonic and fermionic ladder-operator algebra.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_traits::Zero;
use thiserror::Error;

use crate::Expr;

use crate::math::{
    FreeAssociativePolynomial, FreeAssociativeWord, NoncommutativeError, NoncommutativeLimits,
    NoncommutativeResource,
};

/// Statistics selecting canonical commutation or anticommutation relations.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum QuantumStatistics {
    /// Bosonic ladder operators, with commutator equal to the identity.
    Bosonic,
    /// Fermionic ladder operators, with anticommutator equal to the identity.
    Fermionic,
}

/// Kind of one finite-mode ladder operator.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum LadderKind {
    /// Creation operator, written a†.
    Creation,
    /// Annihilation operator, written a.
    Annihilation,
}

/// A ladder letter carrying a zero-based mode index.
///
/// Its total order places creation letters before annihilation letters, then
/// orders each kind by increasing mode. This is also the canonical word order.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct LadderOperator {
    kind: LadderKind,
    mode: usize,
}

impl LadderOperator {
    fn new(kind: LadderKind, mode: usize) -> Self {
        Self { kind, mode }
    }

    /// Returns whether this letter creates or annihilates an occupation.
    pub fn kind(&self) -> LadderKind {
        self.kind
    }

    /// Returns this letter's zero-based mode index.
    pub fn mode(&self) -> usize {
        self.mode
    }
}

/// Work and size limits for finite-mode quantum operators and states.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QuantumLimits {
    /// Maximum number of modes in one algebra.
    pub max_modes: usize,
    /// Maximum combined input or retained output operator terms.
    pub max_terms: usize,
    /// Maximum raw or normalized ladder letters in an operator word.
    pub max_degree: usize,
    /// Maximum Cartesian operator-term pairs in one composition.
    pub max_operator_product_pairs: usize,
    /// Maximum word branches visited while reducing one operation to normal order.
    pub max_normalization_work: usize,
    /// Maximum combined input or retained output Fock-state basis terms.
    pub max_state_terms: usize,
    /// Maximum ladder actions performed by one operator-on-state application.
    pub max_state_application_steps: usize,
    /// Maximum occupation allowed in one mode.
    pub max_occupation: u32,
}

impl QuantumLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_modes: usize::MAX,
            max_terms: usize::MAX,
            max_degree: usize::MAX,
            max_operator_product_pairs: usize::MAX,
            max_normalization_work: usize::MAX,
            max_state_terms: usize::MAX,
            max_state_application_steps: usize::MAX,
            max_occupation: u32::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_modes(mut self, value: usize) -> Self {
        self.max_modes = value;
        self
    }

    #[must_use]
    pub const fn with_max_terms(mut self, value: usize) -> Self {
        self.max_terms = value;
        self
    }

    #[must_use]
    pub const fn with_max_degree(mut self, value: usize) -> Self {
        self.max_degree = value;
        self
    }

    #[must_use]
    pub const fn with_max_operator_product_pairs(mut self, value: usize) -> Self {
        self.max_operator_product_pairs = value;
        self
    }

    #[must_use]
    pub const fn with_max_normalization_work(mut self, value: usize) -> Self {
        self.max_normalization_work = value;
        self
    }

    #[must_use]
    pub const fn with_max_state_terms(mut self, value: usize) -> Self {
        self.max_state_terms = value;
        self
    }

    #[must_use]
    pub const fn with_max_state_application_steps(mut self, value: usize) -> Self {
        self.max_state_application_steps = value;
        self
    }

    #[must_use]
    pub const fn with_max_occupation(mut self, value: u32) -> Self {
        self.max_occupation = value;
        self
    }
}

/// Default finite-mode quantum resource limits.
pub const DEFAULT_QUANTUM_LIMITS: QuantumLimits = QuantumLimits::unbounded();

impl Default for QuantumLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

/// Resource categories for bounded quantum-algebra operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuantumResource {
    /// Number of modes in an algebra.
    Modes,
    /// Number of combined input or output operator terms.
    Terms,
    /// Number of ladder letters in an operator word.
    Degree,
    /// Number of operator-term pairs in a composition.
    OperatorProductPairs,
    /// Number of branches visited during normal-order reduction.
    NormalizationWork,
    /// Number of combined input or output state terms.
    StateTerms,
    /// Number of ladder actions during state application.
    StateApplicationSteps,
    /// Occupation in one mode.
    Occupation,
}

/// Typed failures from finite-mode operator and state operations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum QuantumOperatorError {
    /// An operation exceeded one of its configured bounds.
    #[error("{resource:?} limit exceeded: requested {requested}, maximum {maximum}")]
    ResourceLimitExceeded {
        /// The limited resource.
        resource: QuantumResource,
        /// The configured maximum.
        maximum: usize,
        /// The requested amount, or usize::MAX if arithmetic saturated.
        requested: usize,
    },
    /// A requested mode lies outside the finite mode range.
    #[error("mode {mode} is outside the algebra's {mode_count} modes")]
    InvalidMode {
        /// Requested zero-based mode.
        mode: usize,
        /// Number of modes in the algebra.
        mode_count: usize,
    },
    /// An occupation vector does not have one entry per algebra mode.
    #[error("occupation vector has {actual} entries, expected {expected}")]
    OccupationVectorLengthMismatch {
        /// Required mode count.
        expected: usize,
        /// Supplied vector length, or expected plus one when input was too long.
        actual: usize,
    },
    /// Fermion occupations must be either zero or one.
    #[error("fermion mode {mode} has invalid occupation {occupation}; expected zero or one")]
    InvalidFermionOccupation {
        /// Invalid zero-based mode.
        mode: usize,
        /// Supplied occupation.
        occupation: u32,
    },
    /// Operators or states from different statistics, mode counts, or limits cannot combine.
    #[error("quantum algebra mismatch")]
    AlgebraMismatch,
}

/// A finite-mode bosonic or fermionic algebra with explicit resource bounds.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QuantumAlgebra {
    statistics: QuantumStatistics,
    mode_count: usize,
    limits: QuantumLimits,
}

impl QuantumAlgebra {
    /// Creates an algebra with default limits.
    pub fn new(
        statistics: QuantumStatistics,
        mode_count: usize,
    ) -> Result<Self, QuantumOperatorError> {
        Self::with_limits(statistics, mode_count, DEFAULT_QUANTUM_LIMITS)
    }

    /// Creates a bosonic algebra with default limits.
    pub fn bosonic(mode_count: usize) -> Result<Self, QuantumOperatorError> {
        Self::new(QuantumStatistics::Bosonic, mode_count)
    }

    /// Creates a fermionic algebra with default limits.
    pub fn fermionic(mode_count: usize) -> Result<Self, QuantumOperatorError> {
        Self::new(QuantumStatistics::Fermionic, mode_count)
    }

    /// Creates an algebra with caller-selected limits.
    pub fn with_limits(
        statistics: QuantumStatistics,
        mode_count: usize,
        limits: QuantumLimits,
    ) -> Result<Self, QuantumOperatorError> {
        ensure_limit(QuantumResource::Modes, mode_count, limits.max_modes)?;
        Ok(Self {
            statistics,
            mode_count,
            limits,
        })
    }

    /// Returns the algebra's statistics.
    pub fn statistics(&self) -> QuantumStatistics {
        self.statistics
    }

    /// Returns the number of zero-based modes.
    pub fn mode_count(&self) -> usize {
        self.mode_count
    }

    /// Returns the configured resource limits.
    pub fn limits(&self) -> QuantumLimits {
        self.limits
    }

    /// Returns the zero operator.
    pub fn zero(&self) -> QuantumOperator {
        QuantumOperator {
            algebra: self.clone(),
            polynomial: FreeAssociativePolynomial::zero(),
        }
    }

    /// Returns the identity operator.
    pub fn identity(&self) -> Result<QuantumOperator, QuantumOperatorError> {
        self.scalar(Expr::integer(1))
    }

    /// Embeds an exact scalar expression as a central operator coefficient.
    pub fn scalar(&self, coefficient: Expr) -> Result<QuantumOperator, QuantumOperatorError> {
        self.operator_for_word(Vec::new(), coefficient)
    }

    /// Returns the annihilation operator for one mode.
    pub fn annihilation(&self, mode: usize) -> Result<QuantumOperator, QuantumOperatorError> {
        self.ladder(LadderKind::Annihilation, mode)
    }

    /// Returns the creation operator for one mode.
    pub fn creation(&self, mode: usize) -> Result<QuantumOperator, QuantumOperatorError> {
        self.ladder(LadderKind::Creation, mode)
    }

    /// Constructs a unit-amplitude occupation basis state.
    pub fn basis_state(
        &self,
        occupations: impl IntoIterator<Item = u32>,
    ) -> Result<FockState, QuantumOperatorError> {
        let occupations = self.collect_occupations(occupations)?;
        self.superposition([(occupations, Expr::integer(1))])
    }

    /// Returns the all-zero occupation state.
    pub fn vacuum(&self) -> Result<FockState, QuantumOperatorError> {
        self.basis_state(std::iter::repeat_n(0, self.mode_count))
    }

    /// Constructs a finite sparse superposition of occupation basis states.
    ///
    /// Duplicate occupations have exact scalar coefficients added. The raw
    /// input count and retained output count both obey max_state_terms.
    pub fn superposition(
        &self,
        terms: impl IntoIterator<Item = (Vec<u32>, Expr)>,
    ) -> Result<FockState, QuantumOperatorError> {
        let mut amplitudes = BTreeMap::new();
        for (index, (occupations, amplitude)) in terms.into_iter().enumerate() {
            ensure_limit(
                QuantumResource::StateTerms,
                index.saturating_add(1),
                self.limits.max_state_terms,
            )?;
            self.validate_occupations(&occupations)?;
            insert_amplitude(
                &mut amplitudes,
                occupations.into_boxed_slice(),
                amplitude,
                QuantumResource::StateTerms,
                self.limits.max_state_terms,
            )?;
        }
        Ok(FockState {
            algebra: self.clone(),
            amplitudes,
        })
    }

    fn ladder(
        &self,
        kind: LadderKind,
        mode: usize,
    ) -> Result<QuantumOperator, QuantumOperatorError> {
        self.validate_mode(mode)?;
        self.operator_for_word(vec![LadderOperator::new(kind, mode)], Expr::integer(1))
    }

    fn operator_for_word(
        &self,
        letters: Vec<LadderOperator>,
        coefficient: Expr,
    ) -> Result<QuantumOperator, QuantumOperatorError> {
        ensure_limit(
            QuantumResource::Degree,
            letters.len(),
            self.limits.max_degree,
        )?;
        let polynomial = FreeAssociativePolynomial::term_with_limits(
            FreeAssociativeWord::new(letters),
            coefficient,
            &self.free_limits(),
        )
        .map_err(map_free_algebra_error)?;
        Ok(QuantumOperator {
            algebra: self.clone(),
            polynomial,
        })
    }

    fn validate_mode(&self, mode: usize) -> Result<(), QuantumOperatorError> {
        if mode >= self.mode_count {
            return Err(QuantumOperatorError::InvalidMode {
                mode,
                mode_count: self.mode_count,
            });
        }
        Ok(())
    }

    fn collect_occupations(
        &self,
        occupations: impl IntoIterator<Item = u32>,
    ) -> Result<Vec<u32>, QuantumOperatorError> {
        let mut collected = Vec::with_capacity(self.mode_count);
        for occupation in occupations {
            if collected.len() == self.mode_count {
                return Err(QuantumOperatorError::OccupationVectorLengthMismatch {
                    expected: self.mode_count,
                    actual: self.mode_count.saturating_add(1),
                });
            }
            collected.push(occupation);
        }
        self.validate_occupations(&collected)?;
        Ok(collected)
    }

    fn validate_occupations(&self, occupations: &[u32]) -> Result<(), QuantumOperatorError> {
        if occupations.len() != self.mode_count {
            return Err(QuantumOperatorError::OccupationVectorLengthMismatch {
                expected: self.mode_count,
                actual: occupations.len(),
            });
        }
        for (mode, occupation) in occupations.iter().copied().enumerate() {
            if self.statistics == QuantumStatistics::Fermionic && occupation > 1 {
                return Err(QuantumOperatorError::InvalidFermionOccupation { mode, occupation });
            }
            ensure_limit(
                QuantumResource::Occupation,
                occupation as usize,
                self.limits.max_occupation as usize,
            )?;
        }
        Ok(())
    }

    fn free_limits(&self) -> NoncommutativeLimits {
        NoncommutativeLimits {
            max_terms: self.limits.max_terms,
            max_word_length: self.limits.max_degree,
            max_multiplication_pairs: self.limits.max_operator_product_pairs,
        }
    }
}

/// A finite sparse polynomial in normally ordered ladder operators.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QuantumOperator {
    algebra: QuantumAlgebra,
    polynomial: FreeAssociativePolynomial<LadderOperator>,
}

impl QuantumOperator {
    /// Returns the algebra metadata shared by this operator and compatible operands.
    pub fn algebra(&self) -> &QuantumAlgebra {
        &self.algebra
    }

    /// Returns the number of nonzero or domain-restricted normal words.
    pub fn term_count(&self) -> usize {
        self.polynomial.term_count()
    }

    /// Returns whether this is the unrestricted zero operator.
    pub fn is_zero(&self) -> bool {
        self.polynomial.is_zero()
    }

    /// Iterates over normal-ordered terms in deterministic word order.
    pub fn terms(&self) -> impl Iterator<Item = (&FreeAssociativeWord<LadderOperator>, &Expr)> {
        self.polynomial.terms()
    }

    /// Adds compatible operators and collects equal normal words.
    pub fn add(&self, other: &Self) -> Result<Self, QuantumOperatorError> {
        self.ensure_compatible(other)?;
        let polynomial = self
            .polynomial
            .add_with_limits(&other.polynomial, &self.algebra.free_limits())
            .map_err(map_free_algebra_error)?;
        Ok(Self {
            algebra: self.algebra.clone(),
            polynomial,
        })
    }

    /// Subtracts a compatible operator exactly.
    pub fn subtract(&self, other: &Self) -> Result<Self, QuantumOperatorError> {
        self.ensure_compatible(other)?;
        self.add(&other.scale(&Expr::integer(-1))?)
    }

    /// Multiplies every scalar coefficient by a central exact expression.
    pub fn scale(&self, scalar: &Expr) -> Result<Self, QuantumOperatorError> {
        let polynomial = self
            .polynomial
            .scale_with_limits(scalar, &self.algebra.free_limits())
            .map_err(map_free_algebra_error)?;
        Ok(Self {
            algebra: self.algebra.clone(),
            polynomial,
        })
    }

    /// Composes operators by multiplication, with the right operand acting first.
    ///
    /// Free words are multiplied by the shared C14 algebra and then reduced by
    /// the selected canonical commutation or anticommutation relations.
    pub fn compose(&self, right: &Self) -> Result<Self, QuantumOperatorError> {
        self.ensure_compatible(right)?;
        let product = self
            .polynomial
            .mul_with_limits(&right.polynomial, &self.algebra.free_limits())
            .map_err(map_free_algebra_error)?;
        let polynomial = normal_order(&product, &self.algebra)?;
        Ok(Self {
            algebra: self.algebra.clone(),
            polynomial,
        })
    }

    /// Returns the commutator self·other − other·self.
    pub fn commutator(&self, other: &Self) -> Result<Self, QuantumOperatorError> {
        self.compose(other)?.subtract(&other.compose(self)?)
    }

    /// Returns the anticommutator self·other + other·self.
    pub fn anticommutator(&self, other: &Self) -> Result<Self, QuantumOperatorError> {
        self.compose(other)?.add(&other.compose(self)?)
    }

    /// Applies this operator to a sparse finite Fock state.
    pub fn apply(&self, state: &FockState) -> Result<FockState, QuantumOperatorError> {
        if self.algebra != state.algebra {
            return Err(QuantumOperatorError::AlgebraMismatch);
        }
        let mut amplitudes = BTreeMap::new();
        let mut application_steps = 0usize;
        for (occupation, amplitude) in &state.amplitudes {
            for (word, operator_coefficient) in self.polynomial.terms() {
                let mut target = occupation.to_vec();
                let mut value = Expr::mul([amplitude.clone(), operator_coefficient.clone()]);
                let mut annihilated = false;
                for ladder in word.generators().iter().rev() {
                    application_steps = application_steps.saturating_add(1);
                    ensure_limit(
                        QuantumResource::StateApplicationSteps,
                        application_steps,
                        self.algebra.limits.max_state_application_steps,
                    )?;
                    if !apply_ladder(&self.algebra, *ladder, &mut target, &mut value)? {
                        let restricted_zero = Expr::mul([Expr::integer(0), value.clone()]);
                        insert_amplitude(
                            &mut amplitudes,
                            occupation.clone(),
                            restricted_zero,
                            QuantumResource::StateTerms,
                            self.algebra.limits.max_state_terms,
                        )?;
                        annihilated = true;
                        break;
                    }
                }
                if !annihilated {
                    insert_amplitude(
                        &mut amplitudes,
                        target.into_boxed_slice(),
                        value,
                        QuantumResource::StateTerms,
                        self.algebra.limits.max_state_terms,
                    )?;
                }
            }
        }
        Ok(FockState {
            algebra: self.algebra.clone(),
            amplitudes,
        })
    }

    fn ensure_compatible(&self, other: &Self) -> Result<(), QuantumOperatorError> {
        if self.algebra != other.algebra {
            return Err(QuantumOperatorError::AlgebraMismatch);
        }
        Ok(())
    }
}

/// A finite sparse superposition of occupation-vector basis states.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FockState {
    algebra: QuantumAlgebra,
    amplitudes: BTreeMap<Box<[u32]>, Expr>,
}

impl FockState {
    /// Returns the algebra metadata defining this state's finite mode basis.
    pub fn algebra(&self) -> &QuantumAlgebra {
        &self.algebra
    }

    /// Returns the number of retained basis states.
    pub fn term_count(&self) -> usize {
        self.amplitudes.len()
    }

    /// Returns whether this is the unrestricted zero state.
    pub fn is_zero(&self) -> bool {
        self.amplitudes.is_empty()
    }

    /// Returns the exact amplitude of an occupation vector, if retained.
    pub fn amplitude(&self, occupations: &[u32]) -> Option<&Expr> {
        self.amplitudes.get(occupations)
    }

    /// Iterates over basis states in deterministic occupation-vector order.
    pub fn terms(&self) -> impl Iterator<Item = (&[u32], &Expr)> {
        self.amplitudes
            .iter()
            .map(|(occupation, amplitude)| (occupation.as_ref(), amplitude))
    }

    /// Adds compatible finite states and collects equal occupation vectors.
    pub fn add(&self, other: &Self) -> Result<Self, QuantumOperatorError> {
        if self.algebra != other.algebra {
            return Err(QuantumOperatorError::AlgebraMismatch);
        }
        ensure_limit(
            QuantumResource::StateTerms,
            self.amplitudes.len().saturating_add(other.amplitudes.len()),
            self.algebra.limits.max_state_terms,
        )?;
        let mut amplitudes = BTreeMap::new();
        for (occupation, amplitude) in &self.amplitudes {
            insert_amplitude(
                &mut amplitudes,
                occupation.clone(),
                amplitude.clone(),
                QuantumResource::StateTerms,
                self.algebra.limits.max_state_terms,
            )?;
        }
        for (occupation, amplitude) in &other.amplitudes {
            insert_amplitude(
                &mut amplitudes,
                occupation.clone(),
                amplitude.clone(),
                QuantumResource::StateTerms,
                self.algebra.limits.max_state_terms,
            )?;
        }
        Ok(Self {
            algebra: self.algebra.clone(),
            amplitudes,
        })
    }

    /// Multiplies every basis amplitude by a central exact scalar expression.
    pub fn scale(&self, scalar: &Expr) -> Result<Self, QuantumOperatorError> {
        let mut amplitudes = BTreeMap::new();
        for (occupation, amplitude) in &self.amplitudes {
            insert_amplitude(
                &mut amplitudes,
                occupation.clone(),
                Expr::mul([scalar.clone(), amplitude.clone()]),
                QuantumResource::StateTerms,
                self.algebra.limits.max_state_terms,
            )?;
        }
        Ok(Self {
            algebra: self.algebra.clone(),
            amplitudes,
        })
    }
}

fn normal_order(
    polynomial: &FreeAssociativePolynomial<LadderOperator>,
    algebra: &QuantumAlgebra,
) -> Result<FreeAssociativePolynomial<LadderOperator>, QuantumOperatorError> {
    let mut normal_terms = BTreeMap::new();
    let mut work = 0usize;
    for (word, coefficient) in polynomial.terms() {
        ensure_limit(
            QuantumResource::Degree,
            word.len(),
            algebra.limits.max_degree,
        )?;
        let mut pending = Vec::new();
        enqueue_reduction(
            &mut pending,
            (word.generators().to_vec(), coefficient.clone()),
            &mut work,
            algebra.limits,
        )?;
        while let Some((letters, coefficient)) = pending.pop() {
            let mut duplicate_fermion_letter = false;
            let mut inversion = None;
            for index in 0..letters.len().saturating_sub(1) {
                let left = letters[index];
                let right = letters[index + 1];
                if algebra.statistics == QuantumStatistics::Fermionic
                    && left.kind == right.kind
                    && left.mode == right.mode
                {
                    duplicate_fermion_letter = true;
                    break;
                }
                if is_normal_order_inversion(left, right) {
                    inversion = Some(index);
                    break;
                }
            }

            if duplicate_fermion_letter {
                let guarded_zero = Expr::mul([Expr::integer(0), coefficient]);
                insert_operator_term(&mut normal_terms, Vec::new(), guarded_zero, algebra.limits)?;
                continue;
            }

            let Some(index) = inversion else {
                insert_operator_term(&mut normal_terms, letters, coefficient, algebra.limits)?;
                continue;
            };

            let left = letters[index];
            let right = letters[index + 1];
            let fermionic_swap = algebra.statistics == QuantumStatistics::Fermionic;
            let swapped_coefficient = if fermionic_swap {
                Expr::mul([Expr::integer(-1), coefficient.clone()])
            } else {
                coefficient.clone()
            };
            let mut swapped = letters.clone();
            swapped.swap(index, index + 1);
            enqueue_reduction(
                &mut pending,
                (swapped, swapped_coefficient),
                &mut work,
                algebra.limits,
            )?;

            if left.kind == LadderKind::Annihilation
                && right.kind == LadderKind::Creation
                && left.mode == right.mode
            {
                let mut contracted = letters;
                contracted.drain(index..index + 2);
                enqueue_reduction(
                    &mut pending,
                    (contracted, coefficient),
                    &mut work,
                    algebra.limits,
                )?;
            }
        }
    }

    FreeAssociativePolynomial::from_terms_with_limits(normal_terms, &algebra.free_limits())
        .map_err(map_free_algebra_error)
}

fn enqueue_reduction(
    pending: &mut Vec<(Vec<LadderOperator>, Expr)>,
    state: (Vec<LadderOperator>, Expr),
    work: &mut usize,
    limits: QuantumLimits,
) -> Result<(), QuantumOperatorError> {
    let requested = work.saturating_add(1);
    ensure_limit(
        QuantumResource::NormalizationWork,
        requested,
        limits.max_normalization_work,
    )?;
    *work = requested;
    pending.push(state);
    Ok(())
}

fn is_normal_order_inversion(left: LadderOperator, right: LadderOperator) -> bool {
    if left.kind == right.kind {
        left.mode > right.mode
    } else {
        left.kind == LadderKind::Annihilation && right.kind == LadderKind::Creation
    }
}

fn insert_operator_term(
    terms: &mut BTreeMap<FreeAssociativeWord<LadderOperator>, Expr>,
    letters: Vec<LadderOperator>,
    coefficient: Expr,
    limits: QuantumLimits,
) -> Result<(), QuantumOperatorError> {
    ensure_limit(QuantumResource::Degree, letters.len(), limits.max_degree)?;
    let word = FreeAssociativeWord::new(letters);
    if let Some(previous) = terms.get(&word) {
        let combined = Expr::add([previous.clone(), coefficient]);
        if is_unrestricted_zero(&combined) {
            terms.remove(&word);
        } else {
            terms.insert(word, combined);
        }
    } else if !is_unrestricted_zero(&coefficient) {
        ensure_limit(
            QuantumResource::Terms,
            terms.len().saturating_add(1),
            limits.max_terms,
        )?;
        terms.insert(word, coefficient);
    }
    Ok(())
}

fn apply_ladder(
    algebra: &QuantumAlgebra,
    ladder: LadderOperator,
    occupations: &mut [u32],
    amplitude: &mut Expr,
) -> Result<bool, QuantumOperatorError> {
    let mode = ladder.mode;
    match (algebra.statistics, ladder.kind) {
        (QuantumStatistics::Bosonic, LadderKind::Annihilation) => {
            let occupation = occupations[mode];
            if occupation == 0 {
                return Ok(false);
            }
            occupations[mode] -= 1;
            *amplitude = Expr::mul([amplitude.clone(), Expr::integer(BigInt::from(occupation))]);
        }
        (QuantumStatistics::Bosonic, LadderKind::Creation) => {
            let Some(next) = occupations[mode].checked_add(1) else {
                return Err(QuantumOperatorError::ResourceLimitExceeded {
                    resource: QuantumResource::Occupation,
                    maximum: algebra.limits.max_occupation as usize,
                    requested: usize::MAX,
                });
            };
            ensure_limit(
                QuantumResource::Occupation,
                next as usize,
                algebra.limits.max_occupation as usize,
            )?;
            occupations[mode] = next;
        }
        (QuantumStatistics::Fermionic, kind) => {
            let occupation = occupations[mode];
            let occupied = occupation == 1;
            if (kind == LadderKind::Creation && occupied)
                || (kind == LadderKind::Annihilation && !occupied)
            {
                return Ok(false);
            }
            let odd_prefix = occupations[..mode]
                .iter()
                .fold(false, |parity, value| parity ^ (*value == 1));
            if odd_prefix {
                *amplitude = Expr::mul([Expr::integer(-1), amplitude.clone()]);
            }
            let next_occupation = u32::from(kind == LadderKind::Creation);
            ensure_limit(
                QuantumResource::Occupation,
                next_occupation as usize,
                algebra.limits.max_occupation as usize,
            )?;
            occupations[mode] = next_occupation;
        }
    }
    Ok(true)
}

fn insert_amplitude(
    amplitudes: &mut BTreeMap<Box<[u32]>, Expr>,
    occupations: Box<[u32]>,
    amplitude: Expr,
    resource: QuantumResource,
    maximum: usize,
) -> Result<(), QuantumOperatorError> {
    if let Some(previous) = amplitudes.get(&occupations) {
        let combined = Expr::add([previous.clone(), amplitude]);
        if is_unrestricted_zero(&combined) {
            amplitudes.remove(&occupations);
        } else {
            amplitudes.insert(occupations, combined);
        }
    } else if !is_unrestricted_zero(&amplitude) {
        ensure_limit(resource, amplitudes.len().saturating_add(1), maximum)?;
        amplitudes.insert(occupations, amplitude);
    }
    Ok(())
}

fn is_unrestricted_zero(expression: &Expr) -> bool {
    expression.domain_conditions().is_empty()
        && expression
            .as_rational()
            .is_some_and(|coefficient| coefficient.numer().is_zero())
}

fn ensure_limit(
    resource: QuantumResource,
    requested: usize,
    maximum: usize,
) -> Result<(), QuantumOperatorError> {
    if requested > maximum {
        return Err(QuantumOperatorError::ResourceLimitExceeded {
            resource,
            maximum,
            requested,
        });
    }
    Ok(())
}

fn map_free_algebra_error(error: NoncommutativeError) -> QuantumOperatorError {
    match error {
        NoncommutativeError::ResourceLimitExceeded {
            resource,
            maximum,
            requested,
        } => QuantumOperatorError::ResourceLimitExceeded {
            resource: match resource {
                NoncommutativeResource::Terms => QuantumResource::Terms,
                NoncommutativeResource::WordLength => QuantumResource::Degree,
                NoncommutativeResource::MultiplicationPairs => {
                    QuantumResource::OperatorProductPairs
                }
            },
            maximum,
            requested,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bosonic_commutator_vacuum_action_and_number_eigenvalue_are_exact() {
        let algebra = QuantumAlgebra::bosonic(1).unwrap();
        let annihilation = algebra.annihilation(0).unwrap();
        let creation = algebra.creation(0).unwrap();
        assert_eq!(
            annihilation.commutator(&creation).unwrap(),
            algebra.identity().unwrap()
        );

        let vacuum = algebra.vacuum().unwrap();
        assert!(annihilation.apply(&vacuum).unwrap().is_zero());

        let n_state = algebra.basis_state([4]).unwrap();
        let number_operator = creation.compose(&annihilation).unwrap();
        let result = number_operator.apply(&n_state).unwrap();
        assert_eq!(result.amplitude(&[4]), Some(&Expr::integer(4)));
    }

    #[test]
    fn fermionic_anticommutator_nilpotence_and_mode_swap_sign_are_exact() {
        let algebra = QuantumAlgebra::fermionic(2).unwrap();
        let annihilation = algebra.annihilation(0).unwrap();
        let creation = algebra.creation(0).unwrap();
        assert_eq!(
            annihilation.anticommutator(&creation).unwrap(),
            algebra.identity().unwrap()
        );
        assert!(annihilation.compose(&annihilation).unwrap().is_zero());
        assert!(creation.compose(&creation).unwrap().is_zero());

        let create_zero = algebra.creation(0).unwrap();
        let create_one = algebra.creation(1).unwrap();
        let zero_then_one = create_zero.compose(&create_one).unwrap();
        let one_then_zero = create_one.compose(&create_zero).unwrap();
        assert!(zero_then_one.add(&one_then_zero).unwrap().is_zero());

        let vacuum = algebra.vacuum().unwrap();
        let positive = zero_then_one.apply(&vacuum).unwrap();
        let negative = one_then_zero.apply(&vacuum).unwrap();
        assert_eq!(positive.amplitude(&[1, 1]), Some(&Expr::integer(1)));
        assert_eq!(negative.amplitude(&[1, 1]), Some(&Expr::integer(-1)));
    }

    #[test]
    fn operator_composition_is_associative_after_normal_reduction() {
        let algebra = QuantumAlgebra::bosonic(1).unwrap();
        let annihilation = algebra.annihilation(0).unwrap();
        let creation = algebra.creation(0).unwrap();
        let lhs = creation
            .compose(&annihilation)
            .unwrap()
            .compose(&creation)
            .unwrap();
        let rhs = creation
            .compose(&annihilation.compose(&creation).unwrap())
            .unwrap();
        assert_eq!(lhs, rhs);
    }

    #[test]
    fn occupation_and_mode_validation_and_limits_are_typed() {
        let fermions = QuantumAlgebra::fermionic(1).unwrap();
        assert!(matches!(
            fermions.basis_state([2]),
            Err(QuantumOperatorError::InvalidFermionOccupation { mode: 0, .. })
        ));
        assert!(matches!(
            fermions.creation(1),
            Err(QuantumOperatorError::InvalidMode { mode: 1, .. })
        ));

        let limits = QuantumLimits {
            max_terms: 0,
            ..QuantumLimits::default()
        };
        let no_terms = QuantumAlgebra::with_limits(QuantumStatistics::Bosonic, 1, limits).unwrap();
        assert!(matches!(
            no_terms.identity(),
            Err(QuantumOperatorError::ResourceLimitExceeded {
                resource: QuantumResource::Terms,
                ..
            })
        ));

        let limits = QuantumLimits {
            max_operator_product_pairs: 0,
            ..QuantumLimits::default()
        };
        let no_products =
            QuantumAlgebra::with_limits(QuantumStatistics::Bosonic, 1, limits).unwrap();
        assert!(matches!(
            no_products
                .annihilation(0)
                .unwrap()
                .compose(&no_products.creation(0).unwrap()),
            Err(QuantumOperatorError::ResourceLimitExceeded {
                resource: QuantumResource::OperatorProductPairs,
                ..
            })
        ));

        let limits = QuantumLimits {
            max_occupation: 0,
            ..QuantumLimits::default()
        };
        let empty_occupation_limit =
            QuantumAlgebra::with_limits(QuantumStatistics::Fermionic, 1, limits).unwrap();
        assert!(matches!(
            empty_occupation_limit
                .creation(0)
                .unwrap()
                .apply(&empty_occupation_limit.vacuum().unwrap()),
            Err(QuantumOperatorError::ResourceLimitExceeded {
                resource: QuantumResource::Occupation,
                ..
            })
        ));

        let limits = QuantumLimits {
            max_degree: 1,
            ..QuantumLimits::default()
        };
        let bounded = QuantumAlgebra::with_limits(QuantumStatistics::Bosonic, 1, limits).unwrap();
        assert!(matches!(
            bounded
                .annihilation(0)
                .unwrap()
                .compose(&bounded.creation(0).unwrap()),
            Err(QuantumOperatorError::ResourceLimitExceeded {
                resource: QuantumResource::Degree,
                ..
            })
        ));

        let limits = QuantumLimits {
            max_normalization_work: 1,
            ..QuantumLimits::default()
        };
        let bounded = QuantumAlgebra::with_limits(QuantumStatistics::Bosonic, 1, limits).unwrap();
        assert!(matches!(
            bounded
                .annihilation(0)
                .unwrap()
                .compose(&bounded.creation(0).unwrap()),
            Err(QuantumOperatorError::ResourceLimitExceeded {
                resource: QuantumResource::NormalizationWork,
                ..
            })
        ));
    }
}
