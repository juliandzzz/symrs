//! Three-valued reasoning over explicit facts, exact arithmetic and real geometry.

mod arithmetic;
#[cfg(test)]
mod contracts;
mod predicate;
mod properties;
mod refinement;

pub use predicate::Predicate;
pub use refinement::refine;

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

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

const NEGATIVE: u8 = 0b001;
const ZERO: u8 = 0b010;
const POSITIVE: u8 = 0b100;
const NONZERO: u8 = NEGATIVE | POSITIVE;
const NONNEGATIVE: u8 = ZERO | POSITIVE;
const NONPOSITIVE: u8 = NEGATIVE | ZERO;
const ALL_SIGNS: u8 = NEGATIVE | ZERO | POSITIVE;

/// Optional decision procedure supplied by a higher layer (for example integer QE).
/// Invoked only for defined operands when all built-in procedures abstained.
pub trait AssumptionOracle: std::fmt::Debug + Send + Sync {
    fn decide(&self, facts: &LocalFacts, query: &Predicate) -> PredicateDecision;
}

/// Ordered facts, indexed by exact operand for local inference and free symbol
/// for connected-component projection in the arithmetic solvers.
#[derive(Clone, Debug, Default)]
pub struct Assumptions {
    local: LocalFacts,
    oracle: Option<Arc<dyn AssumptionOracle>>,
}

impl PartialEq for Assumptions {
    fn eq(&self, other: &Self) -> bool {
        self.local == other.local
            && match (&self.oracle, &other.oracle) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
    }
}

impl Eq for Assumptions {}

/// Only this lower tier is visible to the arithmetic solvers: no recursive dispatch.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LocalFacts {
    facts: Vec<(Predicate, bool)>,
    operands: HashMap<Expr, Vec<usize>>,
    symbols: HashMap<Symbol, Vec<usize>>,
}

/// Inconsistent assertion.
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
}

impl Assumptions {
    /// Creates an empty assumption environment.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Install a final decision procedure, shared by cloned branch scopes.
    #[must_use]
    pub fn with_oracle(mut self, oracle: impl AssumptionOracle + 'static) -> Self {
        self.oracle = Some(Arc::new(oracle));
        self
    }

    /// Returns the number of stored facts.
    #[must_use]
    pub fn len(&self) -> usize {
        self.local.facts().len()
    }

    /// Returns whether the environment contains no facts.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.local.is_empty()
    }

    /// Iterates over stored predicates and their asserted truth values.
    pub fn facts(&self) -> impl ExactSizeIterator<Item = (&Predicate, bool)> {
        self.local.facts()
    }

    /// Records a fact if it does not contradict the current knowledge.
    ///
    /// # Errors
    /// An established contradiction leaves the original environment intact.
    pub fn assume(&mut self, predicate: Predicate, holds: bool) -> Result<(), AssumptionError> {
        if let Predicate::Not(inner) = predicate {
            return self.assume(*inner, !holds);
        }
        if let Predicate::Any(terms) = &predicate
            && !holds
        {
            let mut candidate = self.clone();
            for term in terms {
                candidate.assume(term.clone(), false)?;
            }
            *self = candidate;
            return Ok(());
        }
        if self.local.asserted(&predicate) == Some(holds) {
            return Ok(());
        }
        let outside_domain = predicate.requires_real_operands()
            && predicate.operands().into_iter().any(|e| {
                self.local.property(&Predicate::Real(e.clone())) == PredicateDecision::False
            });
        if outside_domain || self.decide_raw(&predicate) == decision_for_equality(!holds) {
            return Err(AssumptionError::Contradiction {
                predicate,
                asserted: holds,
            });
        }
        self.local.insert(predicate, holds);
        Ok(())
    }

    pub(crate) fn equality_class(&self, seed: &Expr) -> Vec<Expr> {
        self.local.equality_class(seed)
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
        if !self.domains_proved(predicate) {
            return PredicateDecision::Unknown;
        }
        self.decide_raw(predicate)
    }

    pub(crate) fn domains_proved(&self, predicate: &Predicate) -> bool {
        predicate.operands().iter().all(|expr| {
            expr.domain_conditions()
                .iter()
                .all(|condition| self.decide_domain_condition(condition) == PredicateDecision::True)
        })
    }

    /// As `decide`, delegating unresolved defined queries to a trusted oracle.
    #[must_use]
    pub fn decide_with_oracle(
        &self,
        predicate: &Predicate,
        oracle: &dyn AssumptionOracle,
    ) -> PredicateDecision {
        if !self.domains_proved(predicate) {
            return PredicateDecision::Unknown;
        }
        let answer = self.decide_raw(predicate);
        if answer == PredicateDecision::Unknown && symrs_core::check_cancelled().is_ok() {
            oracle.decide(&self.local, predicate)
        } else {
            answer
        }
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
            result = result.and(self.decide_raw_domain_condition(&current));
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
            Predicate::Real(x) | Predicate::Finite(x) if x == &variable_expression => {
                PredicateDecision::True
            }
            Predicate::Not(inner) => self
                .decide_at_real_algebraic_root(inner, variable, value)?
                .negate(),
            Predicate::Any(terms) => {
                let mut answer = PredicateDecision::False;
                for term in terms {
                    answer = answer.or(self.decide_at_real_algebraic_root(term, variable, value)?);
                    if answer == PredicateDecision::True {
                        break;
                    }
                }
                answer
            }
            Predicate::Equal { left, right }
            | Predicate::NotEqual { left, right }
            | Predicate::Less(left, right)
            | Predicate::LessOrEqual(left, right)
            | Predicate::Greater(left, right)
            | Predicate::GreaterOrEqual(left, right) => {
                let (_, accepted) = predicate.comparison().expect("binary order test");
                compare_variable_with_rational(left, right, &variable_expression, value)?
                    .map(|order| decision_for_equality(accepted.contains(&order)))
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
        if self.local.unknown_order_domain(predicate) {
            return PredicateDecision::Unknown;
        }
        if let Some(truth) = self.local.asserted(predicate) {
            return decision_for_equality(truth);
        }
        if let Some(truth) = self.local.forced_alternative(predicate) {
            return decision_for_equality(truth);
        }
        match predicate {
            Predicate::Any(terms) => {
                return terms.iter().fold(PredicateDecision::False, |answer, term| {
                    answer.or(self.decide_raw(term))
                });
            }
            Predicate::Not(term) => return self.decide_raw(term).negate(),
            Predicate::PositiveInteger(x) => {
                return self
                    .decide_raw(&Predicate::Integer(x.clone()))
                    .and(self.decide_raw(&Predicate::positive(x.clone())));
            }
            _ => {}
        }
        let local = self.local.decide_local(predicate);
        if local != PredicateDecision::Unknown {
            return local;
        }
        let result = arithmetic::decide(&self.local, predicate);
        if result == PredicateDecision::Unknown
            && let Some(oracle) = &self.oracle
            && symrs_core::check_cancelled().is_ok()
        {
            return oracle.decide(&self.local, predicate);
        }
        result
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
}

impl LocalFacts {
    /// The original assertion order, without any recursive solver entry point.
    pub fn facts(&self) -> impl ExactSizeIterator<Item = (&Predicate, bool)> {
        self.facts.iter().map(|(fact, truth)| (fact, *truth))
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.facts.is_empty()
    }

    /// Only facts transitively sharing a free symbol with the query.
    /// Returns `None` when cancellation interrupts traversal.
    pub fn connected(&self, variables: &[Symbol]) -> Option<Vec<(&Predicate, bool)>> {
        let mut pending = variables.to_vec();
        let mut reached: HashSet<_> = variables.iter().cloned().collect();
        let mut seen = HashSet::new();
        let mut facts = Vec::new();
        while let Some(symbol) = pending.pop() {
            for (predicate, truth) in self.mentioning(&symbol) {
                symrs_core::check_cancelled().ok()?;
                if !seen.insert(predicate) {
                    continue;
                }
                for expr in predicate.operands() {
                    for next in expr.free_symbols_iter() {
                        if reached.insert(next.clone()) {
                            pending.push(next.clone());
                        }
                    }
                }
                facts.push((predicate, truth));
            }
        }
        Some(facts)
    }

    fn insert(&mut self, predicate: Predicate, holds: bool) {
        let index = self.facts.len();
        for operand in predicate.operands() {
            let positions = self.operands.entry(operand.clone()).or_default();
            if positions.last() != Some(&index) {
                positions.push(index);
            }
            for symbol in operand.free_symbols_iter() {
                let positions = self.symbols.entry(symbol.clone()).or_default();
                if positions.last() != Some(&index) {
                    positions.push(index);
                }
            }
        }
        self.facts.push((predicate, holds));
    }

    fn incident(&self, expr: &Expr) -> impl Iterator<Item = (&Predicate, bool)> {
        self.indexed(self.operands.get(expr))
    }

    fn mentioning(&self, symbol: &Symbol) -> impl Iterator<Item = (&Predicate, bool)> {
        self.indexed(self.symbols.get(symbol))
    }

    fn indexed<'a>(
        &'a self,
        positions: Option<&'a Vec<usize>>,
    ) -> impl Iterator<Item = (&'a Predicate, bool)> {
        positions.into_iter().flatten().map(|&idx| {
            let (fact, truth) = &self.facts[idx];
            (fact, *truth)
        })
    }

    // Legacy sign inference uses the ambient real line. An explicit non-real
    // declaration blocks that default, but not a real-valued projection.
    fn unknown_order_domain(&self, predicate: &Predicate) -> bool {
        predicate.requires_real_operands() && predicate.operands().into_iter().any(|operand| {
            operand.free_symbols_iter().any(|symbol| {
                self.mentioning(symbol).any(|(fact,truth)| matches!(fact,Predicate::Real(x) if !truth && x.as_symbol()==Some(symbol)))
            }) && self.property(&Predicate::Real(operand.clone())) != PredicateDecision::True
        })
    }

    fn asserted(&self, predicate: &Predicate) -> Option<bool> {
        let first = *predicate.operands().first()?;
        self.incident(first)
            .find_map(|(known, truth)| (predicate == known).then_some(truth))
    }

    /// Local property evidence without arithmetic or oracle dispatch.
    #[must_use]
    pub fn decide_local(&self, predicate: &Predicate) -> PredicateDecision {
        if let Some(truth) = self.asserted(predicate) {
            return decision_for_equality(truth);
        }
        let exact = exact_decision(predicate);
        if exact != PredicateDecision::Unknown {
            return exact;
        }
        match predicate {
            Predicate::Equal { left, right } => self.decide_equality(left, right),
            Predicate::NotEqual { left, right } => self.decide_equality(left, right).negate(),
            Predicate::Positive(expression) => self.decide_sign(expression, POSITIVE),
            Predicate::NonNegative(expression) => self.decide_sign(expression, NONNEGATIVE),
            Predicate::Negative(expression) => self.decide_sign(expression, NEGATIVE),
            Predicate::NonPositive(expression) => self.decide_sign(expression, NONPOSITIVE),
            Predicate::Less(a, b) => self.decide_sign(&(a - b), NEGATIVE),
            Predicate::LessOrEqual(a, b) => self.decide_sign(&(a - b), NONPOSITIVE),
            Predicate::Greater(a, b) => self.decide_sign(&(a - b), POSITIVE),
            Predicate::GreaterOrEqual(a, b) => self.decide_sign(&(a - b), NONNEGATIVE),
            _ => self.property(predicate),
        }
    }

    /// Unit propagation on a retained disjunction. Its other literals are
    /// tested locally, never recursively through the same disjunction.
    fn forced_alternative(&self, query: &Predicate) -> Option<bool> {
        let first = *query.operands().first()?;
        for (fact, holds) in self.incident(first) {
            let Predicate::Any(terms) = fact else {
                continue;
            };
            if !holds {
                continue;
            }
            let mut selected = None;
            for term in terms {
                if self.decide_local(term) == PredicateDecision::False {
                    continue;
                }
                let polarity = term == query;
                if (!polarity && term.complement() != *query)
                    || selected.is_some_and(|previous| previous != polarity)
                {
                    selected = None;
                    break;
                }
                selected = Some(polarity);
            }
            if selected.is_some() {
                return selected;
            }
        }
        None
    }

    /// Congruence is directional: equal inputs imply equal outputs, not conversely.
    fn congruent(&self, a: &Expr, b: &Expr) -> bool {
        let mut pending = vec![(a, b)];
        let mut seen = HashSet::new();
        while let Some((a, b)) = pending.pop() {
            if a == b || !seen.insert((a, b)) || self.equality_class(a).contains(b) {
                continue;
            }
            if !a.domain_conditions().is_empty()
                || !b.domain_conditions().is_empty()
                || symrs_core::check_cancelled().is_err()
            {
                return false;
            }
            match (a.view(), b.view()) {
                (
                    ExprView::Function {
                        function: f,
                        args: xs,
                    },
                    ExprView::Function {
                        function: g,
                        args: ys,
                    },
                ) if f == g && xs.len() == ys.len() => pending.extend(xs.iter().zip(ys)),
                (ExprView::Add(xs), ExprView::Add(ys)) | (ExprView::Mul(xs), ExprView::Mul(ys))
                    if xs.len() == ys.len() =>
                {
                    pending.extend(xs.iter().zip(ys))
                }
                (
                    ExprView::Pow {
                        base: x,
                        exponent: m,
                    },
                    ExprView::Pow {
                        base: y,
                        exponent: n,
                    },
                ) if m == n => pending.push((x, y)),
                (
                    ExprView::RationalPow {
                        base: x,
                        exponent: m,
                    },
                    ExprView::RationalPow {
                        base: y,
                        exponent: n,
                    },
                ) if m == n => pending.push((x, y)),
                _ => return false,
            }
        }
        true
    }

    fn decide_equality(&self, left: &Expr, right: &Expr) -> PredicateDecision {
        let left_class = self.equality_class(left);
        let right_class = self.equality_class(right);
        if intersects(&left_class, &right_class) || self.congruent(left, right) {
            return PredicateDecision::True;
        }
        for member in &left_class {
            for (p, truth) in self.incident(member) {
                if let Some((a, b)) = disequality_pair(p, truth)
                    && (right_class.contains(a) || right_class.contains(b))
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
        if self.sign_mask(&left_class) & self.sign_mask(&right_class) == 0
            || self.incompatible_properties(left, right)
        {
            PredicateDecision::False
        } else {
            PredicateDecision::Unknown
        }
    }

    pub(crate) fn equality_class(&self, seed: &Expr) -> Vec<Expr> {
        let mut class = vec![seed.clone()];
        let mut seen = HashSet::from([seed.clone()]);
        let mut index = 0;
        while index < class.len() {
            let member = class[index].clone();
            for (predicate, truth) in self.incident(&member) {
                if let Some((a, b)) = equality_pair(predicate, truth) {
                    let other = if a == &member { b } else { a };
                    if seen.insert(other.clone()) {
                        class.push(other.clone());
                    }
                }
            }
            index += 1;
        }
        class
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
        self.sign_mask_in_class(class, &mut visiting, true)
    }

    fn sign_mask_for_expression(&self, expression: &Expr, visiting: &mut HashSet<Expr>) -> u8 {
        if symrs_core::check_cancelled().is_err() {
            return ALL_SIGNS;
        }
        let class = self.equality_class(expression);
        if class.iter().any(|member| visiting.contains(member)) {
            return self.sign_mask_in_class(&class, visiting, false);
        }
        let inserted = class
            .iter()
            .filter(|member| visiting.insert((*member).clone()))
            .cloned()
            .collect::<Vec<_>>();
        let signs = self.sign_mask_in_class(&class, visiting, true);
        for member in inserted {
            visiting.remove(&member);
        }
        signs
    }

    fn sign_mask_in_class(
        &self,
        class: &[Expr],
        visiting: &mut HashSet<Expr>,
        infer_structure: bool,
    ) -> u8 {
        if symrs_core::check_cancelled().is_err() {
            return ALL_SIGNS;
        }
        let mut signs = ALL_SIGNS;
        for member in class {
            for (predicate, truth) in self.incident(member) {
                signs &= sign_constraint(predicate, truth);
                if let Some((first, second)) = disequality_pair(predicate, truth) {
                    let other = if first == member { second } else { first };
                    if self.equality_class(other).contains(&Expr::integer(0)) {
                        signs &= NONZERO;
                    }
                }
            }
            signs &= exact_algebraic_sign_mask(member);
            if infer_structure {
                signs &= self.structural_sign_mask(member, visiting);
                signs &= self.trigonometric_interval_sign_mask(member);
            }
        }
        signs
    }

    fn structural_sign_mask(&self, expression: &Expr, visiting: &mut HashSet<Expr>) -> u8 {
        if symrs_core::check_cancelled().is_err() || !is_real_expression(expression) {
            return ALL_SIGNS;
        }
        match expression.view() {
            ExprView::Add(terms) => self
                .unit_power_difference_sign(terms, visiting)
                .unwrap_or_else(|| {
                    sum_sign_masks(
                        terms
                            .iter()
                            .map(|term| self.sign_mask_for_expression(term, visiting)),
                    )
                }),
            ExprView::Mul(factors) => factors.iter().fold(POSITIVE, |signs, factor| {
                multiply_sign_masks(signs, self.sign_mask_for_expression(factor, visiting))
            }),
            ExprView::Pow { base, exponent } => {
                integer_power_sign_mask(self.sign_mask_for_expression(base, visiting), exponent)
            }
            ExprView::RationalPow { base, exponent } => {
                rational_power_sign_mask(self.sign_mask_for_expression(base, visiting), exponent)
            }
            ExprView::Function { function, args } => match (function.name(), args) {
                ("sinh" | "Sinh" | "tanh" | "Tanh", [argument]) => {
                    self.sign_mask_for_expression(argument, visiting)
                }
                ("sqrt" | "Sqrt", [argument]) => {
                    let base_signs = self.sign_mask_for_expression(argument, visiting);
                    if is_nonnegative_signs(base_signs) {
                        rational_power_sign_mask(base_signs, &BigRational::new(1.into(), 2.into()))
                    } else {
                        ALL_SIGNS
                    }
                }
                ("principal_power" | "real_power", [base, exponent]) => {
                    if let Some(exp) = exponent.as_rational() {
                        let base_signs = self.sign_mask_for_expression(base, visiting);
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
        if self.sign_mask_for_expression(base, visiting) != POSITIVE {
            return None;
        }
        let difference = Expr::add([base.clone(), Expr::integer(-1)]);
        let signs = self.sign_mask_for_expression(&difference, visiting);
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
        self.sign_mask_in_class(&class, &mut HashSet::new(), false)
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
        Predicate::Integer(expression) => crate::math::is_exact_integer(expression),
        _ => PredicateDecision::Unknown,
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
        (Predicate::PositiveInteger(_), true) => POSITIVE,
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
    fn independent_facts_scale_past_the_old_bound() {
        let mut assumptions = Assumptions::new();
        for index in 0usize..2048 {
            let fact = Predicate::positive(Expr::symbol(format!("x{index}")));
            assumptions.assume(fact.clone(), true).unwrap();
            if (index + 1).is_power_of_two() {
                assert_eq!(assumptions.len(), index + 1);
                assert_eq!(assumptions.decide(&fact), PredicateDecision::True);
            }
        }
    }
}
