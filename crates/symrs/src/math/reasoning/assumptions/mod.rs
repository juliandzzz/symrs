//! Conservative exact sign and equality assumptions for real expressions.
//!
//! This module combines explicit facts with the existing exact rational
//! predicates. It is not a general inequality solver: symbolic facts propagate
//! only through equality classes and sign implications.

mod algebraic_root;
mod decision;
mod equality;
mod sign_inference;

use std::collections::HashSet;

use thiserror::Error;

use crate::expr::{DomainCondition, Expr};
use crate::math::numeric_predicates::PredicateDecision;

/// Three-valued guard outcome for conservative rewrite preconditions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GuardResult {
    True,
    False,
    Unknown,
}

/// Maximum number of explicit facts retained by one environment.
pub const MAX_ASSUMPTION_FACTS: usize = 128;

const NEGATIVE: u8 = 0b001;
const ZERO: u8 = 0b010;
const POSITIVE: u8 = 0b100;
const NONZERO: u8 = NEGATIVE | POSITIVE;
const NONNEGATIVE: u8 = ZERO | POSITIVE;
const NONPOSITIVE: u8 = NEGATIVE | ZERO;
const ALL_SIGNS: u8 = NEGATIVE | ZERO | POSITIVE;
const MAX_SIGN_INFERENCE_DEPTH: usize = 64;

/// A supported real sign or equality predicate over exact expressions.
///
/// Sign predicates refer to zero. General symbolic comparisons such as x < y
/// are outside this slice; express a difference as a sign predicate when that
/// is the intended condition.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum Predicate {
    /// Tests equality of two expressions.
    Equal { left: Expr, right: Expr },
    /// Tests inequality of two expressions.
    NotEqual { left: Expr, right: Expr },
    /// Tests whether an expression is strictly positive.
    Positive(Expr),
    /// Tests whether an expression is nonnegative.
    NonNegative(Expr),
    /// Tests whether an expression is strictly negative.
    Negative(Expr),
    /// Tests whether an expression is nonpositive.
    NonPositive(Expr),
}

impl Predicate {
    /// Constructs an equality predicate.
    #[must_use]
    pub fn equal(left: Expr, right: Expr) -> Self {
        Self::Equal { left, right }
    }

    /// Constructs an inequality predicate.
    #[must_use]
    pub fn not_equal(left: Expr, right: Expr) -> Self {
        Self::NotEqual { left, right }
    }

    /// Constructs a strict positivity predicate.
    #[must_use]
    pub fn positive(expression: Expr) -> Self {
        Self::Positive(expression)
    }

    /// Constructs a nonnegativity predicate.
    #[must_use]
    pub fn nonnegative(expression: Expr) -> Self {
        Self::NonNegative(expression)
    }

    /// Constructs a strict negativity predicate.
    #[must_use]
    pub fn negative(expression: Expr) -> Self {
        Self::Negative(expression)
    }

    /// Constructs a nonpositivity predicate.
    #[must_use]
    pub fn nonpositive(expression: Expr) -> Self {
        Self::NonPositive(expression)
    }

    /// Returns the logical complement within the supported predicate class.
    #[must_use]
    pub fn complement(&self) -> Self {
        match self {
            Self::Equal { left, right } => Self::not_equal(left.clone(), right.clone()),
            Self::NotEqual { left, right } => Self::equal(left.clone(), right.clone()),
            Self::Positive(expression) => Self::nonpositive(expression.clone()),
            Self::NonNegative(expression) => Self::negative(expression.clone()),
            Self::Negative(expression) => Self::nonnegative(expression.clone()),
            Self::NonPositive(expression) => Self::positive(expression.clone()),
        }
    }

    pub(crate) fn operands(&self) -> Vec<&Expr> {
        match self {
            Self::Equal { left, right } | Self::NotEqual { left, right } => vec![left, right],
            Self::Positive(expression)
            | Self::NonNegative(expression)
            | Self::Negative(expression)
            | Self::NonPositive(expression) => vec![expression],
        }
    }
}

/// A conservative set of explicit exact sign and equality facts.
///
/// Fact insertion is transactional: an inconsistent or over-limit fact does
/// not change the environment. Equality is closed transitively; sign facts are
/// propagated through those equality classes and sign implications.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Assumptions {
    facts: Vec<(Predicate, bool)>,
}

/// Errors while constructing a consistent bounded assumption environment.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum AssumptionError {
    /// The asserted fact contradicts exact arithmetic or another stored fact.
    #[error("assumption contradicts the current environment")]
    Contradiction {
        /// The predicate whose asserted truth value was rejected.
        predicate: Predicate,
        /// The truth value that could not be added.
        asserted: bool,
    },
    /// The number of facts would exceed the fixed environment bound.
    #[error("assumption environment exceeds the {limit} fact limit")]
    ResourceLimit {
        /// Maximum number of facts accepted by this environment.
        limit: usize,
    },
}

impl Assumptions {
    /// Creates an empty assumption environment.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of stored facts.
    #[must_use]
    pub fn len(&self) -> usize {
        self.facts.len()
    }

    /// Returns whether the environment contains no facts.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.facts.is_empty()
    }

    /// Iterates over stored predicates and their asserted truth values.
    pub fn facts(&self) -> impl Iterator<Item = (&Predicate, bool)> {
        self.facts
            .iter()
            .map(|(predicate, truth)| (predicate, *truth))
    }

    /// Adds an asserted predicate value, rejecting contradictions and limits.
    ///
    /// An asserted false value records the predicate's logical complement.
    /// Unknown is never treated as either truth value.
    ///
    /// # Errors
    /// Returns Contradiction if the new fact conflicts with exact arithmetic or
    /// existing facts, and ResourceLimit if the fact cap would be exceeded.
    pub fn assume(&mut self, predicate: Predicate, holds: bool) -> Result<(), AssumptionError> {
        if self
            .facts
            .iter()
            .any(|(known, truth)| known == &predicate && *truth == holds)
        {
            return Ok(());
        }
        if self.facts.len() >= MAX_ASSUMPTION_FACTS {
            return Err(AssumptionError::ResourceLimit {
                limit: MAX_ASSUMPTION_FACTS,
            });
        }

        let mut candidate = self.facts.clone();
        candidate.push((predicate, holds));
        for index in 0..candidate.len() {
            let (checked_predicate, checked_truth) = &candidate[index];
            let reduced = candidate
                .iter()
                .enumerate()
                .filter(|(other_index, _)| *other_index != index)
                .map(|(_, fact)| fact.clone())
                .collect();
            let other_facts = Self { facts: reduced };
            let decision = other_facts.decide_raw(checked_predicate);
            if (decision == PredicateDecision::True && !checked_truth)
                || (decision == PredicateDecision::False && *checked_truth)
            {
                return Err(AssumptionError::Contradiction {
                    predicate: checked_predicate.clone(),
                    asserted: *checked_truth,
                });
            }
        }
        self.facts = candidate;
        Ok(())
    }

    /// Returns a copy with one additional fact, preserving the original set.
    ///
    /// # Errors
    /// Returns the same errors as assume.
    pub fn with_assumption(
        &self,
        predicate: Predicate,
        holds: bool,
    ) -> Result<Self, AssumptionError> {
        let mut result = self.clone();
        result.assume(predicate, holds)?;
        Ok(result)
    }

    /// Decides a supported predicate using exact arithmetic and stored facts.
    /// A symbolic result with no sufficient facts remains Unknown.
    #[must_use]
    pub fn decide(&self, predicate: &Predicate) -> PredicateDecision {
        for expression in predicate.operands() {
            for condition in expression.domain_conditions() {
                if self.decide_domain_condition(condition) != PredicateDecision::True {
                    return PredicateDecision::Unknown;
                }
            }
        }
        self.decide_raw(predicate)
    }

    /// Decides a stored expression domain restriction conservatively.
    ///
    /// Recognized package predicates are real.positive, real.nonnegative,
    /// real.negative, real.nonpositive, real.zero, real.nonzero, algebra.equal,
    /// and algebra.not_equal with their expected argument counts. Other package
    /// predicates remain Unknown.
    #[must_use]
    pub fn decide_domain_condition(&self, condition: &DomainCondition) -> PredicateDecision {
        let mut pending = vec![condition.clone()];
        let mut seen = HashSet::new();
        let mut result = PredicateDecision::True;
        while let Some(current) = pending.pop() {
            if !seen.insert(current.clone()) {
                continue;
            }
            match &current {
                DomainCondition::NonZero(expression) => {
                    pending.extend(expression.domain_conditions().iter().cloned());
                }
                DomainCondition::Predicate { args, .. } => {
                    for expression in args.iter() {
                        pending.extend(expression.domain_conditions().iter().cloned());
                    }
                }
            }
            result = tri_and(result, self.decide_raw_domain_condition(&current));
            if result == PredicateDecision::False {
                return result;
            }
        }
        result
    }

    /// Converts a decision to the existing proof-relevant guard vocabulary.
    /// Unknown remains GuardResult::Unknown and cannot authorize a guarded
    /// rewrite.
    #[must_use]
    pub fn decide_guard(&self, predicate: &Predicate) -> GuardResult {
        match self.decide(predicate) {
            PredicateDecision::True => GuardResult::True,
            PredicateDecision::False => GuardResult::False,
            PredicateDecision::Unknown => GuardResult::Unknown,
        }
    }
}

fn tri_and(left: PredicateDecision, right: PredicateDecision) -> PredicateDecision {
    match (left, right) {
        (PredicateDecision::False, _) | (_, PredicateDecision::False) => PredicateDecision::False,
        (PredicateDecision::True, PredicateDecision::True) => PredicateDecision::True,
        _ => PredicateDecision::Unknown,
    }
}

#[cfg(test)]
mod tests;
