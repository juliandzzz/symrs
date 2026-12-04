use std::cmp::Ordering;

use num_rational::BigRational;

use crate::expr::{DomainCondition, Expr, ExprView, Symbol};
use crate::math::numeric_predicates::PredicateDecision;
use crate::math::{RealAlgebraic, RealAlgebraicError};

use super::decision::exact_decision;
use super::{Assumptions, NEGATIVE, NONNEGATIVE, NONPOSITIVE, POSITIVE, Predicate, ZERO};

impl Assumptions {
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
