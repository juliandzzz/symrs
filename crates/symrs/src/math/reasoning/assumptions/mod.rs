//! Conservative exact sign and equality assumptions for real expressions.
//!
//! This module combines explicit facts with the existing exact rational
//! predicates. It is not a general inequality solver: symbolic facts propagate
//! only through equality classes and sign implications.

use std::cmp::Ordering;
use std::collections::HashSet;

use num_rational::BigRational;
use num_traits::{One, Signed};
use thiserror::Error;

use crate::expr::{DomainCondition, Expr, ExprView, Symbol};
use crate::math::numeric_predicates::{
    PredicateDecision, exact_equal, exact_greater_or_equal, exact_less_or_equal, exact_not_equal,
    exact_sign_mask as exact_algebraic_sign_mask, integer_power_sign_mask, is_exact_negative,
    is_exact_positive, is_real_expression, multiply_sign_masks, rational_power_sign_mask,
    sum_sign_masks,
};
use crate::math::rational_power::RealPowerRequirement;
use crate::math::{
    REAL_POWER_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE, RealAlgebraic,
    RealAlgebraicError,
};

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

    pub(crate) fn decide_at_real_algebraic_root(
        &self,
        predicate: &Predicate,
        variable: &Symbol,
        value: &RealAlgebraic,
    ) -> Result<PredicateDecision, RealAlgebraicError> {
        if predicate
            .operands()
            .iter()
            .any(|operand| !operand.domain_conditions().is_empty())
        {
            return Ok(PredicateDecision::Unknown);
        }
        let exact = exact_decision(predicate);
        if exact != PredicateDecision::Unknown {
            return Ok(exact);
        }
        let variable_expression = Expr::symbol(variable.name());
        let references_variable = predicate
            .operands()
            .iter()
            .any(|operand| operand.contains_symbol(variable));
        if !references_variable {
            return Ok(self.decide(predicate));
        }
        let decision = match predicate {
            Predicate::Positive(expression) if expression == &variable_expression => {
                decision_for_algebraic_sign(algebraic_sign(value)?, POSITIVE)
            }
            Predicate::NonNegative(expression) if expression == &variable_expression => {
                decision_for_algebraic_sign(algebraic_sign(value)?, NONNEGATIVE)
            }
            Predicate::Negative(expression) if expression == &variable_expression => {
                decision_for_algebraic_sign(algebraic_sign(value)?, NEGATIVE)
            }
            Predicate::NonPositive(expression) if expression == &variable_expression => {
                decision_for_algebraic_sign(algebraic_sign(value)?, NONPOSITIVE)
            }
            Predicate::Equal { left, right } => {
                compare_variable_with_rational(left, right, &variable_expression, value)?
                    .map(|ordering| decision_for_equality(ordering == Ordering::Equal))
                    .unwrap_or(PredicateDecision::Unknown)
            }
            Predicate::NotEqual { left, right } => {
                compare_variable_with_rational(left, right, &variable_expression, value)?
                    .map(|ordering| decision_for_equality(ordering != Ordering::Equal))
                    .unwrap_or(PredicateDecision::Unknown)
            }
            _ => PredicateDecision::Unknown,
        };
        Ok(decision)
    }

    pub(crate) fn decide_domain_condition_at_real_algebraic_root(
        &self,
        condition: &DomainCondition,
        variable: &Symbol,
        value: &RealAlgebraic,
    ) -> Result<PredicateDecision, RealAlgebraicError> {
        let expressions = match condition {
            DomainCondition::NonZero(expression) => vec![expression],
            DomainCondition::Predicate { args, .. } => args.iter().collect::<Vec<_>>(),
        };
        if !expressions
            .iter()
            .any(|expression| expression.contains_symbol(variable))
        {
            return Ok(self.decide_domain_condition(condition));
        }
        if expressions
            .iter()
            .any(|expression| !expression.domain_conditions().is_empty())
        {
            return Ok(PredicateDecision::Unknown);
        }
        let predicate = match condition {
            DomainCondition::NonZero(expression) => {
                Some(Predicate::not_equal(expression.clone(), Expr::integer(0)))
            }
            DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                ("real.positive" | "symrs::math::real_positive", [expression]) => {
                    Some(Predicate::positive(expression.clone()))
                }
                ("real.nonnegative" | "symrs::math::real_nonnegative", [expression]) => {
                    Some(Predicate::nonnegative(expression.clone()))
                }
                ("real.negative", [expression]) => Some(Predicate::negative(expression.clone())),
                ("real.nonpositive", [expression]) => {
                    Some(Predicate::nonpositive(expression.clone()))
                }
                ("real.zero", [expression]) => {
                    Some(Predicate::equal(expression.clone(), Expr::integer(0)))
                }
                ("real.nonzero", [expression]) => {
                    Some(Predicate::not_equal(expression.clone(), Expr::integer(0)))
                }
                ("algebra.equal", [left, right]) => {
                    Some(Predicate::equal(left.clone(), right.clone()))
                }
                ("algebra.not_equal", [left, right]) => {
                    Some(Predicate::not_equal(left.clone(), right.clone()))
                }
                _ => None,
            },
        };
        match predicate {
            Some(predicate) => self.decide_at_real_algebraic_root(&predicate, variable, value),
            None => Ok(PredicateDecision::Unknown),
        }
    }

    fn decide_raw(&self, predicate: &Predicate) -> PredicateDecision {
        let exact = exact_decision(predicate);
        if exact != PredicateDecision::Unknown {
            return exact;
        }
        match predicate {
            Predicate::Equal { left, right } => self.decide_equality(left, right),
            Predicate::NotEqual { left, right } => match self.decide_equality(left, right) {
                PredicateDecision::True => PredicateDecision::False,
                PredicateDecision::False => PredicateDecision::True,
                PredicateDecision::Unknown => PredicateDecision::Unknown,
            },
            Predicate::Positive(expression) => self.decide_sign(expression, POSITIVE),
            Predicate::NonNegative(expression) => self.decide_sign(expression, NONNEGATIVE),
            Predicate::Negative(expression) => self.decide_sign(expression, NEGATIVE),
            Predicate::NonPositive(expression) => self.decide_sign(expression, NONPOSITIVE),
        }
    }

    fn decide_equality(&self, left: &Expr, right: &Expr) -> PredicateDecision {
        let left_class = self.equality_class(left);
        let right_class = self.equality_class(right);
        if intersects(&left_class, &right_class) {
            return PredicateDecision::True;
        }
        for (predicate, truth) in &self.facts {
            if let Some((first, second)) = disequality_pair(predicate, *truth) {
                let first_class = self.equality_class(first);
                let second_class = self.equality_class(second);
                if (intersects(&left_class, &first_class)
                    && intersects(&right_class, &second_class))
                    || (intersects(&left_class, &second_class)
                        && intersects(&right_class, &first_class))
                {
                    return PredicateDecision::False;
                }
            }
        }
        for left_member in &left_class {
            for right_member in &right_class {
                match exact_equal(left_member, right_member) {
                    PredicateDecision::True => return PredicateDecision::True,
                    PredicateDecision::False => return PredicateDecision::False,
                    PredicateDecision::Unknown => {}
                }
            }
        }
        if self.sign_mask(&left_class) & self.sign_mask(&right_class) == 0 {
            PredicateDecision::False
        } else {
            PredicateDecision::Unknown
        }
    }

    fn decide_raw_domain_condition(&self, condition: &DomainCondition) -> PredicateDecision {
        match condition {
            DomainCondition::NonZero(expression) => {
                self.decide_raw(&Predicate::not_equal(expression.clone(), Expr::integer(0)))
            }
            DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                ("real.positive" | "symrs::math::real_positive", [value]) => {
                    self.decide_raw(&Predicate::positive(value.clone()))
                }
                ("real.nonnegative" | "symrs::math::real_nonnegative", [value]) => {
                    self.decide_raw(&Predicate::nonnegative(value.clone()))
                }
                ("real.negative", [value]) => self.decide_raw(&Predicate::negative(value.clone())),
                ("real.nonpositive", [value]) => {
                    self.decide_raw(&Predicate::nonpositive(value.clone()))
                }
                ("real.zero", [value]) => {
                    self.decide_raw(&Predicate::equal(value.clone(), Expr::integer(0)))
                }
                ("real.nonzero", [value]) => {
                    self.decide_raw(&Predicate::not_equal(value.clone(), Expr::integer(0)))
                }
                ("algebra.equal", [left, right]) => {
                    self.decide_raw(&Predicate::equal(left.clone(), right.clone()))
                }
                ("algebra.not_equal", [left, right]) => {
                    self.decide_raw(&Predicate::not_equal(left.clone(), right.clone()))
                }
                (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                    let (Some(base), Some(exponent)) = (base.as_rational(), exponent.as_rational())
                    else {
                        return PredicateDecision::Unknown;
                    };
                    if RealPowerRequirement::from_exponent(exponent).accepts_rational(base) {
                        PredicateDecision::True
                    } else {
                        PredicateDecision::False
                    }
                }
                (REAL_POWER_DOMAIN_PREDICATE, [base, exponent])
                    if exponent.as_rational().is_some() =>
                {
                    self.decide_raw(&Predicate::positive(base.clone()))
                }
                _ => PredicateDecision::Unknown,
            },
        }
    }

    pub(crate) fn equality_class(&self, seed: &Expr) -> Vec<Expr> {
        let mut class = vec![seed.clone()];
        loop {
            let previous_len = class.len();
            for (predicate, truth) in &self.facts {
                if let Some((left, right)) = equality_pair(predicate, *truth) {
                    let left_present = class.iter().any(|member| member == left);
                    let right_present = class.iter().any(|member| member == right);
                    if left_present && !right_present {
                        class.push(right.clone());
                    } else if right_present && !left_present {
                        class.push(left.clone());
                    }
                }
            }
            if class.len() == previous_len {
                return class;
            }
        }
    }

    fn decide_sign(&self, expression: &Expr, accepted_signs: u8) -> PredicateDecision {
        let signs = self.sign_mask(&self.equality_class(expression));
        if signs == 0 {
            PredicateDecision::Unknown
        } else if signs & !accepted_signs == 0 {
            PredicateDecision::True
        } else if signs & accepted_signs == 0 {
            PredicateDecision::False
        } else {
            PredicateDecision::Unknown
        }
    }

    fn sign_mask(&self, class: &[Expr]) -> u8 {
        let mut visiting = class.iter().cloned().collect::<HashSet<_>>();
        self.sign_mask_in_class(class, &mut visiting, 0, true)
    }

    fn sign_mask_for_expression(
        &self,
        expression: &Expr,
        visiting: &mut HashSet<Expr>,
        depth: usize,
    ) -> u8 {
        if depth > MAX_SIGN_INFERENCE_DEPTH {
            return ALL_SIGNS;
        }
        let class = self.equality_class(expression);
        if class.iter().any(|member| visiting.contains(member)) {
            return self.sign_mask_in_class(&class, visiting, depth, false);
        }
        let inserted = class
            .iter()
            .filter(|member| visiting.insert((*member).clone()))
            .cloned()
            .collect::<Vec<_>>();
        let signs = self.sign_mask_in_class(&class, visiting, depth + 1, true);
        for member in inserted {
            visiting.remove(&member);
        }
        signs
    }

    fn sign_mask_in_class(
        &self,
        class: &[Expr],
        visiting: &mut HashSet<Expr>,
        depth: usize,
        infer_structure: bool,
    ) -> u8 {
        if depth > MAX_SIGN_INFERENCE_DEPTH {
            return ALL_SIGNS;
        }
        let zero_class = self.equality_class(&Expr::integer(0));
        let mut signs = ALL_SIGNS;
        if intersects(class, &zero_class) {
            signs &= ZERO;
        }
        for (predicate, truth) in &self.facts {
            match predicate {
                Predicate::Positive(expression)
                | Predicate::NonNegative(expression)
                | Predicate::Negative(expression)
                | Predicate::NonPositive(expression)
                    if class.iter().any(|member| member == expression) =>
                {
                    signs &= sign_constraint(predicate, *truth);
                }
                _ => {}
            }
            if let Some((first, second)) = disequality_pair(predicate, *truth) {
                let first_class = self.equality_class(first);
                let second_class = self.equality_class(second);
                if (intersects(class, &first_class) && intersects(&zero_class, &second_class))
                    || (intersects(class, &second_class) && intersects(&zero_class, &first_class))
                {
                    signs &= NONZERO;
                }
            }
        }
        for member in class {
            signs &= exact_algebraic_sign_mask(member);
            if infer_structure {
                signs &= self.structural_sign_mask(member, visiting, depth + 1);
                signs &= self.trigonometric_interval_sign_mask(member);
            }
        }
        signs
    }

    fn structural_sign_mask(
        &self,
        expression: &Expr,
        visiting: &mut HashSet<Expr>,
        depth: usize,
    ) -> u8 {
        if depth > MAX_SIGN_INFERENCE_DEPTH || !is_real_expression(expression) {
            return ALL_SIGNS;
        }
        match expression.view() {
            ExprView::Add(terms) => self
                .unit_power_difference_sign(terms, visiting, depth)
                .unwrap_or_else(|| {
                    sum_sign_masks(
                        terms
                            .iter()
                            .map(|term| self.sign_mask_for_expression(term, visiting, depth + 1)),
                    )
                }),
            ExprView::Mul(factors) => factors.iter().fold(POSITIVE, |signs, factor| {
                multiply_sign_masks(
                    signs,
                    self.sign_mask_for_expression(factor, visiting, depth + 1),
                )
            }),
            ExprView::Pow { base, exponent } => integer_power_sign_mask(
                self.sign_mask_for_expression(base, visiting, depth + 1),
                exponent,
            ),
            ExprView::RationalPow { base, exponent } => rational_power_sign_mask(
                self.sign_mask_for_expression(base, visiting, depth + 1),
                exponent,
            ),
            ExprView::Function { function, args } => match (function.name(), args) {
                ("sinh" | "Sinh" | "tanh" | "Tanh", [argument]) => {
                    self.sign_mask_for_expression(argument, visiting, depth + 1)
                }
                ("sqrt" | "Sqrt", [argument]) => {
                    let base_signs = self.sign_mask_for_expression(argument, visiting, depth + 1);
                    if is_nonnegative_signs(base_signs) {
                        rational_power_sign_mask(base_signs, &BigRational::new(1.into(), 2.into()))
                    } else {
                        ALL_SIGNS
                    }
                }
                ("principal_power" | "real_power", [base, exponent]) => {
                    if let Some(exp) = exponent.as_rational() {
                        let base_signs = self.sign_mask_for_expression(base, visiting, depth + 1);
                        if is_nonnegative_signs(base_signs) {
                            rational_power_sign_mask(base_signs, exp)
                        } else {
                            ALL_SIGNS
                        }
                    } else {
                        ALL_SIGNS
                    }
                }
                _ => ALL_SIGNS,
            },
            ExprView::Rational(_) | ExprView::Symbol(_) => ALL_SIGNS,
        }
    }

    fn unit_power_difference_sign(
        &self,
        terms: &[Expr],
        visiting: &mut HashSet<Expr>,
        depth: usize,
    ) -> Option<u8> {
        let [constant, term] = terms else { return None };
        let constant = constant.as_rational()?;
        let (factor, power) = match term.view() {
            ExprView::Mul([factor, power]) => (factor.as_rational()?.clone(), power),
            _ => (BigRational::one(), term),
        };
        if constant != &-factor.clone() {
            return None;
        }
        let (base, decreasing) = match power.view() {
            ExprView::RationalPow { base, exponent } => (base, exponent.is_negative()),
            ExprView::Function {
                function,
                args: [base],
            } if matches!(function.name(), "sqrt" | "Sqrt") => (base, false),
            _ => return None,
        };
        if self.sign_mask_for_expression(base, visiting, depth + 1) != POSITIVE {
            return None;
        }
        let difference = Expr::add([base.clone(), Expr::integer(-1)]);
        let signs = self.sign_mask_for_expression(&difference, visiting, depth + 1);
        let multiplier = if decreasing ^ factor.is_negative() {
            NEGATIVE
        } else {
            POSITIVE
        };
        Some(multiply_sign_masks(multiplier, signs))
    }

    fn trigonometric_interval_sign_mask(&self, expression: &Expr) -> u8 {
        if !is_real_expression(expression) {
            return ALL_SIGNS;
        }
        let ExprView::Function { function, args } = expression.view() else {
            return ALL_SIGNS;
        };
        let [argument] = args else {
            return ALL_SIGNS;
        };
        let name = function.name();
        if !["sin", "Sin", "cos", "Cos", "tan", "Tan"].contains(&name) {
            return ALL_SIGNS;
        }

        let pi = Expr::apply("Pi", []);
        let half_pi = Expr::mul([
            Expr::rational(1, 2).expect("one half is rational"),
            pi.clone(),
        ]);
        let three_half_pi = Expr::mul([
            Expr::rational(3, 2).expect("three halves is rational"),
            pi.clone(),
        ]);
        let negative_argument = Expr::mul([Expr::integer(-1), argument.clone()]);
        let pi_minus_argument =
            Expr::add([pi.clone(), Expr::mul([Expr::integer(-1), argument.clone()])]);
        let pi_plus_argument = Expr::add([pi.clone(), argument.clone()]);
        let half_pi_minus_argument = Expr::add([
            half_pi.clone(),
            Expr::mul([Expr::integer(-1), argument.clone()]),
        ]);
        let half_pi_plus_argument = Expr::add([half_pi.clone(), argument.clone()]);
        let argument_minus_half_pi = Expr::add([
            argument.clone(),
            Expr::mul([Expr::integer(-1), half_pi.clone()]),
        ]);
        let three_half_pi_minus_argument = Expr::add([
            three_half_pi,
            Expr::mul([Expr::integer(-1), argument.clone()]),
        ]);

        let argument_signs = self.direct_fact_sign_mask(argument);
        let negative_argument_signs = self.direct_fact_sign_mask(&negative_argument);
        let mut signs = ALL_SIGNS;
        match name {
            "sin" | "Sin" => {
                let upper = self.direct_fact_sign_mask(&pi_minus_argument);
                if is_nonnegative_signs(argument_signs) && is_nonnegative_signs(upper) {
                    signs &= if argument_signs == POSITIVE && upper == POSITIVE {
                        POSITIVE
                    } else {
                        NONNEGATIVE
                    };
                }
                let upper = self.direct_fact_sign_mask(&pi_plus_argument);
                if is_nonnegative_signs(negative_argument_signs) && is_nonnegative_signs(upper) {
                    signs &= if negative_argument_signs == POSITIVE && upper == POSITIVE {
                        NEGATIVE
                    } else {
                        NEGATIVE | ZERO
                    };
                }
            }
            "cos" | "Cos" => {
                let left = self.direct_fact_sign_mask(&half_pi_minus_argument);
                let right = self.direct_fact_sign_mask(&half_pi_plus_argument);
                if is_nonnegative_signs(left) && is_nonnegative_signs(right) {
                    signs &= if left == POSITIVE && right == POSITIVE {
                        POSITIVE
                    } else {
                        NONNEGATIVE
                    };
                }
                let left = self.direct_fact_sign_mask(&argument_minus_half_pi);
                let right = self.direct_fact_sign_mask(&three_half_pi_minus_argument);
                if is_nonnegative_signs(left) && is_nonnegative_signs(right) {
                    signs &= if left == POSITIVE && right == POSITIVE {
                        NEGATIVE
                    } else {
                        NEGATIVE | ZERO
                    };
                }
            }
            "tan" | "Tan" => {
                let upper = self.direct_fact_sign_mask(&half_pi_minus_argument);
                if is_nonnegative_signs(argument_signs) && upper == POSITIVE {
                    signs &= if argument_signs == POSITIVE {
                        POSITIVE
                    } else {
                        NONNEGATIVE
                    };
                }
                let upper = self.direct_fact_sign_mask(&half_pi_plus_argument);
                if is_nonnegative_signs(negative_argument_signs) && upper == POSITIVE {
                    signs &= if negative_argument_signs == POSITIVE {
                        NEGATIVE
                    } else {
                        NEGATIVE | ZERO
                    };
                }
            }
            _ => {}
        }
        signs
    }

    fn direct_fact_sign_mask(&self, expression: &Expr) -> u8 {
        let class = self.equality_class(expression);
        self.sign_mask_in_class(&class, &mut HashSet::new(), 0, false)
    }
}

fn tri_and(left: PredicateDecision, right: PredicateDecision) -> PredicateDecision {
    match (left, right) {
        (PredicateDecision::False, _) | (_, PredicateDecision::False) => PredicateDecision::False,
        (PredicateDecision::True, PredicateDecision::True) => PredicateDecision::True,
        _ => PredicateDecision::Unknown,
    }
}

fn algebraic_sign(value: &RealAlgebraic) -> Result<Ordering, RealAlgebraicError> {
    let zero = RealAlgebraic::from_rational(BigRational::from_integer(0.into()))?;
    value.compare(&zero)
}

fn decision_for_algebraic_sign(ordering: Ordering, accepted_signs: u8) -> PredicateDecision {
    let sign = match ordering {
        Ordering::Less => NEGATIVE,
        Ordering::Equal => ZERO,
        Ordering::Greater => POSITIVE,
    };
    if sign & !accepted_signs == 0 {
        PredicateDecision::True
    } else {
        PredicateDecision::False
    }
}

fn compare_variable_with_rational(
    left: &Expr,
    right: &Expr,
    variable: &Expr,
    value: &RealAlgebraic,
) -> Result<Option<Ordering>, RealAlgebraicError> {
    let (constant, reverse) = if left == variable {
        (right, false)
    } else if right == variable {
        (left, true)
    } else {
        return Ok(None);
    };
    if !constant.domain_conditions().is_empty() {
        return Ok(None);
    }
    let ExprView::Rational(rational) = constant.view() else {
        return Ok(None);
    };
    let rational = RealAlgebraic::from_rational(rational.clone())?;
    let ordering = if reverse {
        rational.compare(value)?
    } else {
        value.compare(&rational)?
    };
    Ok(Some(ordering))
}

fn decision_for_equality(equal: bool) -> PredicateDecision {
    if equal {
        PredicateDecision::True
    } else {
        PredicateDecision::False
    }
}

fn exact_decision(predicate: &Predicate) -> PredicateDecision {
    let zero = Expr::integer(0);
    match predicate {
        Predicate::Equal { left, right } => exact_equal(left, right),
        Predicate::NotEqual { left, right } => exact_not_equal(left, right),
        Predicate::Positive(expression) => is_exact_positive(expression),
        Predicate::NonNegative(expression) => exact_greater_or_equal(expression, &zero),
        Predicate::Negative(expression) => is_exact_negative(expression),
        Predicate::NonPositive(expression) => exact_less_or_equal(expression, &zero),
    }
}

fn equality_pair(predicate: &Predicate, truth: bool) -> Option<(&Expr, &Expr)> {
    match (predicate, truth) {
        (Predicate::Equal { left, right }, true) | (Predicate::NotEqual { left, right }, false) => {
            Some((left, right))
        }
        _ => None,
    }
}

fn disequality_pair(predicate: &Predicate, truth: bool) -> Option<(&Expr, &Expr)> {
    match (predicate, truth) {
        (Predicate::NotEqual { left, right }, true) | (Predicate::Equal { left, right }, false) => {
            Some((left, right))
        }
        _ => None,
    }
}

fn intersects(left: &[Expr], right: &[Expr]) -> bool {
    left.iter()
        .any(|left| right.iter().any(|right| left == right))
}

fn sign_constraint(predicate: &Predicate, truth: bool) -> u8 {
    match (predicate, truth) {
        (Predicate::Positive(_), true) | (Predicate::NonPositive(_), false) => POSITIVE,
        (Predicate::Positive(_), false) | (Predicate::NonPositive(_), true) => NONPOSITIVE,
        (Predicate::NonNegative(_), true) | (Predicate::Negative(_), false) => NONNEGATIVE,
        (Predicate::NonNegative(_), false) | (Predicate::Negative(_), true) => NEGATIVE,
        _ => ALL_SIGNS,
    }
}

fn is_nonnegative_signs(signs: u8) -> bool {
    signs != 0 && signs & !NONNEGATIVE == 0
}

#[cfg(test)]
mod tests {
    use crate::expr::{DomainCondition, Expr};
    use crate::math::numeric_predicates::PredicateDecision;

    use super::*;

    #[test]
    fn exact_and_unknown_predicates_remain_tristate() {
        let assumptions = Assumptions::new();
        let x = Expr::symbol("x");
        assert_eq!(
            assumptions.decide(&Predicate::positive(Expr::integer(3))),
            PredicateDecision::True
        );
        assert_eq!(
            assumptions.decide(&Predicate::negative(Expr::integer(3))),
            PredicateDecision::False
        );
        assert_eq!(
            assumptions.decide(&Predicate::positive(x.clone())),
            PredicateDecision::Unknown
        );
        assert_eq!(
            assumptions.decide_guard(&Predicate::positive(x)),
            GuardResult::Unknown
        );
    }

    #[test]
    fn facts_propagate_sign_and_equality_without_general_inequality_reasoning() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let zero = Expr::integer(0);
        let mut assumptions = Assumptions::new();
        assumptions
            .assume(Predicate::equal(x.clone(), y.clone()), true)
            .expect("consistent equality");
        assumptions
            .assume(Predicate::positive(x.clone()), true)
            .expect("consistent sign");
        assert_eq!(
            assumptions.decide(&Predicate::positive(y.clone())),
            PredicateDecision::True
        );
        assert_eq!(
            assumptions.decide(&Predicate::not_equal(y.clone(), zero.clone())),
            PredicateDecision::True
        );
        assert_eq!(
            assumptions.decide(&Predicate::equal(x, zero)),
            PredicateDecision::False
        );
        assert_eq!(
            assumptions.decide(&Predicate::positive(Expr::symbol("unrelated"))),
            PredicateDecision::Unknown
        );
    }

    #[test]
    fn algebraic_equalities_use_exact_path_without_collapsing_unknown_signs() {
        let x = Expr::symbol("x");
        let equivalent_left =
            Expr::add([Expr::mul([Expr::integer(2), x.clone()]), Expr::integer(2)]);
        let equivalent_right = Expr::mul([Expr::integer(2), Expr::add([x, Expr::integer(1)])]);
        let assumptions = Assumptions::new();
        assert_eq!(
            assumptions.decide(&Predicate::equal(
                equivalent_left.clone(),
                equivalent_right.clone(),
            )),
            PredicateDecision::True
        );
        assert_eq!(
            assumptions.decide(&Predicate::not_equal(equivalent_left, equivalent_right)),
            PredicateDecision::False
        );

        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let c = Expr::symbol("c");
        let d = Expr::symbol("d");
        let m = Expr::symbol("m");
        let symbolic_difference = Expr::add([
            Expr::mul([a, d]),
            Expr::mul([Expr::integer(-1), b, c, Expr::add([m, Expr::integer(2)])]),
        ]);
        assert_eq!(
            assumptions.decide(&Predicate::equal(
                symbolic_difference.clone(),
                Expr::integer(0),
            )),
            PredicateDecision::Unknown
        );
        assert_eq!(
            assumptions.decide(&Predicate::not_equal(
                symbolic_difference.clone(),
                Expr::integer(0),
            )),
            PredicateDecision::Unknown
        );
        assert_eq!(
            assumptions.decide(&Predicate::positive(symbolic_difference.clone())),
            PredicateDecision::Unknown
        );
        assert_eq!(
            assumptions.decide(&Predicate::negative(symbolic_difference)),
            PredicateDecision::Unknown
        );
    }

    #[test]
    fn sign_facts_propagate_through_sums_products_and_elementary_functions() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let mut assumptions = Assumptions::new();
        assumptions
            .assume(Predicate::positive(x.clone()), true)
            .expect("positive x");
        assumptions
            .assume(Predicate::nonnegative(y.clone()), true)
            .expect("nonnegative y");

        let sum = Expr::add([x.clone(), y.clone()]);
        assert_eq!(
            assumptions.decide(&Predicate::positive(sum)),
            PredicateDecision::True
        );
        let product = Expr::mul([x.clone(), y]);
        assert_eq!(
            assumptions.decide(&Predicate::nonnegative(product.clone())),
            PredicateDecision::True
        );
        assert_eq!(
            assumptions.decide(&Predicate::positive(product)),
            PredicateDecision::Unknown
        );

        let square = Expr::pow(x.clone(), 2).expect("square");
        assert_eq!(
            assumptions.decide(&Predicate::nonnegative(square.clone())),
            PredicateDecision::True
        );
        assert_eq!(
            assumptions.decide(&Predicate::positive(Expr::apply("exp", [x.clone()]))),
            PredicateDecision::True
        );
        assert_eq!(
            assumptions.decide(&Predicate::positive(Expr::apply("sinh", [x.clone()]))),
            PredicateDecision::True
        );
        assert_eq!(
            assumptions.decide(&Predicate::positive(Expr::apply("cosh", [x.clone()]))),
            PredicateDecision::True
        );
        assert!(matches!(
            Assumptions::new().assume(Predicate::negative(square), true),
            Err(AssumptionError::Contradiction { .. })
        ));
        assert!(matches!(
            Assumptions::new().assume(Predicate::negative(Expr::apply("exp", [x])), true),
            Err(AssumptionError::Contradiction { .. })
        ));
    }

    #[test]
    fn trigonometric_signs_follow_only_proved_pi_intervals() {
        let x = Expr::symbol("x");
        let pi = Expr::apply("Pi", []);
        let half_pi = Expr::mul([
            Expr::rational(1, 2).expect("one half is rational"),
            pi.clone(),
        ]);
        let pi_minus_x = Expr::add([pi.clone(), Expr::mul([Expr::integer(-1), x.clone()])]);
        let half_pi_minus_x =
            Expr::add([half_pi.clone(), Expr::mul([Expr::integer(-1), x.clone()])]);
        let half_pi_plus_x = Expr::add([half_pi, x.clone()]);
        let sine = Expr::apply("sin", [x.clone()]);
        let cosine = Expr::apply("cos", [x.clone()]);
        let tangent = Expr::apply("tan", [x.clone()]);
        let mut assumptions = Assumptions::new();
        assert_eq!(
            assumptions.decide(&Predicate::positive(sine.clone())),
            PredicateDecision::Unknown
        );
        assumptions
            .assume(Predicate::positive(x), true)
            .expect("positive lower interval bound");
        assumptions
            .assume(Predicate::positive(pi_minus_x), true)
            .expect("positive sine upper interval bound");
        assumptions
            .assume(Predicate::positive(half_pi_minus_x), true)
            .expect("positive cosine and tangent upper bound");
        assumptions
            .assume(Predicate::positive(half_pi_plus_x), true)
            .expect("positive cosine lower bound");

        assert_eq!(
            assumptions.decide(&Predicate::positive(sine.clone())),
            PredicateDecision::True
        );
        assert_eq!(
            assumptions.decide(&Predicate::positive(cosine)),
            PredicateDecision::True
        );
        assert_eq!(
            assumptions.decide(&Predicate::positive(tangent)),
            PredicateDecision::True
        );
        assert!(matches!(
            assumptions.assume(Predicate::negative(sine), true),
            Err(AssumptionError::Contradiction { .. })
        ));
    }

    #[test]
    fn contradictions_and_exactly_impossible_facts_are_rejected_transactionally() {
        let x = Expr::symbol("x");
        let mut assumptions = Assumptions::new();
        assumptions
            .assume(Predicate::positive(x.clone()), true)
            .expect("first fact");
        let before = assumptions.clone();
        assert!(matches!(
            assumptions.assume(Predicate::nonpositive(x), true),
            Err(AssumptionError::Contradiction { .. })
        ));
        assert_eq!(assumptions, before);
        assert!(matches!(
            assumptions.assume(Predicate::negative(Expr::integer(0)), true),
            Err(AssumptionError::Contradiction { .. })
        ));
    }

    #[test]
    fn domain_conditions_consume_facts_and_preserve_unknown_package_guards() {
        let x = Expr::symbol("x");
        let inverse = Expr::pow(x.clone(), -1).expect("symbolic inverse");
        let nonzero = DomainCondition::NonZero(x.clone());
        let opaque = DomainCondition::predicate("package::opaque", [x.clone()]);
        let mut assumptions = Assumptions::new();
        assert_eq!(
            assumptions.decide_domain_condition(&nonzero),
            PredicateDecision::Unknown
        );
        assert_eq!(
            assumptions.decide_domain_condition(&opaque),
            PredicateDecision::Unknown
        );
        assumptions
            .assume(Predicate::not_equal(x, Expr::integer(0)), true)
            .expect("nonzero assumption");
        assert_eq!(
            assumptions.decide_domain_condition(&nonzero),
            PredicateDecision::True
        );
        assert_eq!(
            assumptions.decide_domain_condition(&inverse.domain_conditions()[0]),
            PredicateDecision::True
        );
    }

    #[test]
    fn fact_limit_is_exact_and_failed_insertions_do_not_mutate() {
        let mut assumptions = Assumptions::new();
        for index in 0..MAX_ASSUMPTION_FACTS {
            assumptions
                .assume(Predicate::positive(Expr::symbol(format!("x{index}"))), true)
                .expect("fact remains within the cap");
        }
        let before = assumptions.clone();
        assert!(matches!(
            assumptions.assume(Predicate::positive(Expr::symbol("overflow")), true),
            Err(AssumptionError::ResourceLimit {
                limit: MAX_ASSUMPTION_FACTS
            })
        ));
        assert_eq!(assumptions, before);
    }
}
