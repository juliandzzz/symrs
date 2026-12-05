use crate::expr::{DomainCondition, Expr};
use crate::math::numeric_predicates::{
    PredicateDecision, exact_equal, exact_greater_or_equal, exact_less_or_equal, exact_not_equal,
    is_exact_negative, is_exact_positive,
};
use crate::math::rational_power::RealPowerRequirement;
use crate::math::{REAL_POWER_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE};

use super::equality::{disequality_pair, intersects};
use super::{Assumptions, NEGATIVE, NONNEGATIVE, NONPOSITIVE, POSITIVE, Predicate};

impl Assumptions {
    pub(super) fn decide_raw(&self, predicate: &Predicate) -> PredicateDecision {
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

    pub(super) fn decide_raw_domain_condition(
        &self,
        condition: &DomainCondition,
    ) -> PredicateDecision {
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

pub(super) fn exact_decision(predicate: &Predicate) -> PredicateDecision {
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
