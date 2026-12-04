use std::collections::{HashMap, HashSet};

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::math::{
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_ARCCOSH_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
};
use crate::{DomainCondition, Expr, ExprView};

use super::trig::{
    real_nonnegative_trig_form, same_nonzero_trig_form, same_real_nonnegative_trig_form,
    trig_affine_form,
};
use super::{
    DomainImplication, MAX_DOMAIN_REASONING_CONDITIONS, MAX_DOMAIN_REASONING_DEPTH,
    MAX_DOMAIN_REASONING_STEPS,
};

#[derive(Clone, Copy)]
pub(super) struct StepBudget {
    pub(super) remaining: usize,
}

impl StepBudget {
    pub(super) const fn new() -> Self {
        Self {
            remaining: MAX_DOMAIN_REASONING_STEPS,
        }
    }

    fn consume(&mut self) -> bool {
        if self.remaining == 0 {
            return false;
        }
        self.remaining -= 1;
        true
    }
}

struct Reasoner<'a, 'b> {
    assumptions: &'a [DomainCondition],
    nonzero_facts: HashSet<Expr>,
    budget: &'b mut StepBudget,
}

#[derive(Clone, Copy)]
/// Real-base restrictions imposed by a rational-power domain predicate.
enum RealPowerRequirement {
    Real,
    NonZero,
    NonNegative,
    Positive,
}

#[derive(Default)]
struct RealBaseFacts {
    real: bool,
    nonzero: bool,
    nonnegative: bool,
}

impl RealPowerRequirement {
    fn from_exponent(exponent: &num_rational::BigRational) -> Self {
        let denominator_is_even = (exponent.denom() % num_bigint::BigInt::from(2u8)).is_zero();
        if exponent.numer().is_zero() {
            Self::NonZero
        } else if denominator_is_even {
            if exponent.numer().is_negative() {
                Self::Positive
            } else {
                Self::NonNegative
            }
        } else if exponent.numer().is_negative() {
            Self::NonZero
        } else {
            Self::Real
        }
    }
}

impl RealBaseFacts {
    fn satisfy(self, requirement: RealPowerRequirement) -> bool {
        match requirement {
            RealPowerRequirement::Real => self.real,
            RealPowerRequirement::NonZero => self.real && self.nonzero,
            RealPowerRequirement::NonNegative => self.real && self.nonnegative,
            RealPowerRequirement::Positive => self.real && self.nonnegative && self.nonzero,
        }
    }
}

impl<'a, 'b> Reasoner<'a, 'b> {
    fn new(assumptions: &'a [DomainCondition], budget: &'b mut StepBudget) -> Option<Self> {
        if assumptions.len() > MAX_DOMAIN_REASONING_CONDITIONS {
            return None;
        }
        let mut reasoner = Self {
            assumptions,
            nonzero_facts: HashSet::new(),
            budget,
        };
        for condition in assumptions {
            if !reasoner.budget.consume() {
                return None;
            }
            match condition {
                DomainCondition::NonZero(value) => {
                    if !reasoner.add_nonzero_facts(value, 0) {
                        return None;
                    }
                }
                DomainCondition::Predicate { name, args }
                    if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE && args.len() == 1 =>
                {
                    if !reasoner.add_nonzero_facts(&args[0], 0) {
                        return None;
                    }
                }
                DomainCondition::Predicate { name, args }
                    if name.as_ref() == REAL_RATIONAL_POWER_DOMAIN_PREDICATE
                        && args.len() == 2
                        && args[1]
                            .as_rational()
                            .is_some_and(|exponent| !exponent.numer().is_positive()) =>
                {
                    if !reasoner.add_nonzero_facts(&args[0], 0) {
                        return None;
                    }
                }
                DomainCondition::Predicate { name, args }
                    if name.as_ref() == REAL_ARCCOSH_DOMAIN_PREDICATE && args.len() == 1 =>
                {
                    // The real principal ArcCosh domain is exactly u >= 1, so u
                    // is nonzero and each exact product factor of u is nonzero.
                    if !reasoner.add_nonzero_facts(&args[0], 0) {
                        return None;
                    }
                }
                DomainCondition::Predicate { .. } => {}
            }
        }
        Some(reasoner)
    }

    fn add_nonzero_facts(&mut self, expression: &Expr, depth: usize) -> bool {
        if depth > MAX_DOMAIN_REASONING_DEPTH || !self.budget.consume() {
            return false;
        }
        if !self.nonzero_facts.insert(expression.clone()) {
            return true;
        }
        match expression.view() {
            ExprView::Mul(factors) => factors
                .iter()
                .all(|factor| self.add_nonzero_facts(factor, depth + 1)),
            ExprView::Pow { base, exponent } if !exponent.is_zero() => {
                self.add_nonzero_facts(base, depth + 1)
            }
            ExprView::RationalPow { base, .. } => self.add_nonzero_facts(base, depth + 1),
            ExprView::Rational(_)
            | ExprView::Symbol(_)
            | ExprView::Add(_)
            | ExprView::Pow { .. }
            | ExprView::Function { .. } => true,
        }
    }

    fn implies(&mut self, conclusion: &DomainCondition, depth: usize) -> DomainImplication {
        if depth > MAX_DOMAIN_REASONING_DEPTH || !self.budget.consume() {
            return DomainImplication::Unknown;
        }
        if self.assumptions.contains(conclusion) {
            return DomainImplication::Implied;
        }
        if !self.condition_is_defined(conclusion, depth + 1) {
            return DomainImplication::Unknown;
        }
        match conclusion {
            DomainCondition::NonZero(expression) => {
                if self.prove_nonzero(expression, depth + 1) {
                    DomainImplication::Implied
                } else {
                    DomainImplication::Unknown
                }
            }
            DomainCondition::Predicate { name, args }
                if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE && args.len() == 1 =>
            {
                if args[0]
                    .as_rational()
                    .is_some_and(|value| value.is_positive())
                {
                    DomainImplication::Implied
                } else {
                    DomainImplication::Unknown
                }
            }
            DomainCondition::Predicate { name, args }
                if name.as_ref() == RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE
                    && args.len() == 1 =>
            {
                if self.real_nonnegative_trig_form_is_implied(&args[0]) {
                    DomainImplication::Implied
                } else {
                    DomainImplication::Unknown
                }
            }
            DomainCondition::Predicate { name, args }
                if name.as_ref() == REAL_RATIONAL_POWER_DOMAIN_PREDICATE && args.len() == 2 =>
            {
                if self.real_rational_power_domain_is_implied(&args[0], &args[1], depth + 1) {
                    DomainImplication::Implied
                } else {
                    DomainImplication::Unknown
                }
            }
            DomainCondition::Predicate { name, args }
                if name.as_ref() == RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE
                    && args.len() == 1 =>
            {
                if self
                    .real_base_facts(&args[0], depth + 1)
                    .is_some_and(|facts| facts.real && facts.nonnegative)
                {
                    DomainImplication::Implied
                } else {
                    DomainImplication::Unknown
                }
            }
            DomainCondition::Predicate { .. } => DomainImplication::Unknown,
        }
    }

    fn real_rational_power_domain_is_implied(
        &mut self,
        base: &Expr,
        exponent: &Expr,
        depth: usize,
    ) -> bool {
        let Some(exponent) = exponent.as_rational() else {
            return false;
        };
        if base.as_rational().is_some() {
            return crate::math::real_rational_power(base.clone(), exponent.clone()).is_ok();
        }
        self.real_base_facts(base, depth)
            .is_some_and(|facts| facts.satisfy(RealPowerRequirement::from_exponent(exponent)))
    }

    fn real_nonnegative_trig_form_is_implied(&mut self, expression: &Expr) -> bool {
        if real_nonnegative_trig_form(expression).is_none()
            && trig_affine_form(expression).is_none()
        {
            return false;
        }
        for condition in self.assumptions {
            if !self.budget.consume() {
                return false;
            }
            let DomainCondition::Predicate { name, args } = condition else {
                continue;
            };
            if args.len() != 1
                || !matches!(
                    name.as_ref(),
                    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE | REAL_POSITIVE_DOMAIN_PREDICATE
                )
            {
                continue;
            }
            if same_real_nonnegative_trig_form(&args[0], expression) {
                return true;
            }
        }
        false
    }

    fn real_base_facts(&mut self, base: &Expr, depth: usize) -> Option<RealBaseFacts> {
        if depth > MAX_DOMAIN_REASONING_DEPTH {
            return None;
        }
        let mut facts = RealBaseFacts::default();
        if let Some(value) = base.as_rational() {
            facts.real = true;
            facts.nonzero = !value.is_zero();
            facts.nonnegative = !value.is_negative();
        }
        for condition in self.assumptions {
            if !self.budget.consume() {
                return None;
            }
            match condition {
                DomainCondition::Predicate { name, args }
                    if args.len() == 1
                        && matches!(
                            name.as_ref(),
                            REAL_POSITIVE_DOMAIN_PREDICATE
                                | RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE
                        )
                        && same_real_nonnegative_trig_form(&args[0], base) =>
                {
                    facts.real = true;
                    facts.nonnegative = true;
                    if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE {
                        facts.nonzero = true;
                    }
                }
                DomainCondition::Predicate { name, args }
                    if name.as_ref() == REAL_RATIONAL_POWER_DOMAIN_PREDICATE
                        && args.len() == 2
                        && args[0] == *base =>
                {
                    let Some(exponent) = args[1].as_rational() else {
                        continue;
                    };
                    facts.real = true;
                    match RealPowerRequirement::from_exponent(exponent) {
                        RealPowerRequirement::Real => {}
                        RealPowerRequirement::NonZero => facts.nonzero = true,
                        RealPowerRequirement::NonNegative => facts.nonnegative = true,
                        RealPowerRequirement::Positive => {
                            facts.nonzero = true;
                            facts.nonnegative = true;
                        }
                    }
                }
                DomainCondition::NonZero(_) | DomainCondition::Predicate { .. } => {}
            }
        }
        facts.nonzero |= self.prove_nonzero(base, depth + 1);
        Some(facts)
    }

    fn condition_is_defined(&mut self, condition: &DomainCondition, depth: usize) -> bool {
        match condition {
            DomainCondition::NonZero(expression) => self.expression_is_defined(expression, depth),
            DomainCondition::Predicate { args, .. } => args
                .iter()
                .all(|argument| self.expression_is_defined(argument, depth)),
        }
    }

    fn expression_is_defined(&mut self, expression: &Expr, depth: usize) -> bool {
        if depth > MAX_DOMAIN_REASONING_DEPTH || !self.budget.consume() {
            return false;
        }
        expression
            .domain_conditions()
            .iter()
            .all(|condition| self.implies(condition, depth + 1) == DomainImplication::Implied)
    }

    fn prove_nonzero(&mut self, expression: &Expr, depth: usize) -> bool {
        if depth > MAX_DOMAIN_REASONING_DEPTH || !self.budget.consume() {
            return false;
        }
        if expression
            .as_rational()
            .is_some_and(|value| !value.is_zero())
            || self.nonzero_facts.contains(expression)
        {
            return true;
        }
        let nonzero_facts = self.nonzero_facts.iter().cloned().collect::<Vec<_>>();
        for fact in nonzero_facts {
            if same_nonzero_trig_form(&fact, expression)
                || self.same_nonzero_rational_multiple(&fact, expression, depth + 1)
            {
                return true;
            }
        }
        match expression.view() {
            ExprView::Mul(factors) => factors
                .iter()
                .all(|factor| self.prove_nonzero(factor, depth + 1)),
            ExprView::Pow { exponent, .. } if exponent.is_zero() => true,
            ExprView::RationalPow { exponent, .. } if exponent.is_zero() => true,
            ExprView::Pow { base, .. } => self.prove_nonzero(base, depth + 1),
            ExprView::RationalPow { base, .. } => self.prove_nonzero(base, depth + 1),
            ExprView::Rational(_)
            | ExprView::Symbol(_)
            | ExprView::Add(_)
            | ExprView::Function { .. } => false,
        }
    }

    fn same_nonzero_rational_multiple(&mut self, left: &Expr, right: &Expr, depth: usize) -> bool {
        let mut left_terms = HashMap::new();
        let mut right_terms = HashMap::new();
        if !self.collect_rational_linear_terms(
            left,
            &BigRational::one(),
            depth + 1,
            &mut left_terms,
        ) || !self.collect_rational_linear_terms(
            right,
            &BigRational::one(),
            depth + 1,
            &mut right_terms,
        ) || left_terms.is_empty()
            || left_terms.len() != right_terms.len()
        {
            return false;
        }

        let mut ratio: Option<BigRational> = None;
        for (monomial, left_coefficient) in left_terms {
            let Some(right_coefficient) = right_terms.get(&monomial) else {
                return false;
            };
            if right_coefficient.is_zero() {
                return false;
            }
            let current_ratio = left_coefficient / right_coefficient;
            if current_ratio.is_zero()
                || ratio
                    .as_ref()
                    .is_some_and(|previous_ratio| previous_ratio != &current_ratio)
            {
                return false;
            }
            ratio = Some(current_ratio);
        }
        ratio.is_some()
    }

    fn collect_rational_linear_terms(
        &mut self,
        expression: &Expr,
        scale: &BigRational,
        depth: usize,
        terms: &mut HashMap<Expr, BigRational>,
    ) -> bool {
        if depth > MAX_DOMAIN_REASONING_DEPTH || !self.budget.consume() {
            return false;
        }
        match expression.view() {
            ExprView::Rational(value) => {
                add_rational_linear_term(terms, Expr::integer(1), scale * value);
                true
            }
            ExprView::Add(summands) => summands.iter().all(|summand| {
                self.collect_rational_linear_terms(summand, scale, depth + 1, terms)
            }),
            ExprView::Mul(factors) => {
                let mut coefficient = scale.clone();
                let mut non_rational_factors = Vec::with_capacity(factors.len());
                for factor in factors {
                    if !self.budget.consume() {
                        return false;
                    }
                    if let Some(value) = factor.as_rational() {
                        coefficient *= value;
                    } else {
                        non_rational_factors.push(factor.clone());
                    }
                }
                match non_rational_factors.len() {
                    0 => {
                        add_rational_linear_term(terms, Expr::integer(1), coefficient);
                        true
                    }
                    1 => self.collect_rational_linear_terms(
                        &non_rational_factors[0],
                        &coefficient,
                        depth + 1,
                        terms,
                    ),
                    _ => {
                        add_rational_linear_term(
                            terms,
                            Expr::mul(non_rational_factors),
                            coefficient,
                        );
                        true
                    }
                }
            }
            ExprView::Pow { .. }
            | ExprView::RationalPow { .. }
            | ExprView::Symbol(_)
            | ExprView::Function { .. } => {
                add_rational_linear_term(terms, expression.clone(), scale.clone());
                true
            }
        }
    }
}

fn add_rational_linear_term(
    terms: &mut HashMap<Expr, BigRational>,
    monomial: Expr,
    coefficient: BigRational,
) {
    if coefficient.is_zero() {
        return;
    }
    let is_zero = {
        let current = terms
            .entry(monomial.clone())
            .or_insert_with(BigRational::zero);
        *current += coefficient;
        current.is_zero()
    };
    if is_zero {
        terms.remove(&monomial);
    }
}

pub(super) fn implies_condition_with_budget(
    assumptions: &[DomainCondition],
    conclusion: &DomainCondition,
    budget: &mut StepBudget,
) -> DomainImplication {
    let Some(mut reasoner) = Reasoner::new(assumptions, budget) else {
        return DomainImplication::Unknown;
    };
    reasoner.implies(conclusion, 0)
}

pub(super) fn elimination_priority(condition: &DomainCondition) -> u8 {
    match condition {
        DomainCondition::NonZero(expression) => match expression.view() {
            ExprView::Mul(_) | ExprView::Pow { .. } | ExprView::RationalPow { .. } => 0,
            ExprView::Rational(_)
            | ExprView::Symbol(_)
            | ExprView::Add(_)
            | ExprView::Function { .. } => 1,
        },
        DomainCondition::Predicate { name, args }
            if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE && args.len() == 1 =>
        {
            2
        }
        DomainCondition::Predicate { .. } => 3,
    }
}
