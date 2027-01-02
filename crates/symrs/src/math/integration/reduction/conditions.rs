use std::collections::{BTreeSet, HashSet};

use num_bigint::BigInt;
use num_traits::{One, Signed, Zero};

use crate::math::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::math::domain_reasoning::{DomainImplication, implies_condition};
use crate::{DomainCondition, Expr, ExprView, Symbol};

use super::{IntegrationReductionLimits, IntegrationReductionResource, ReductionCheckError};

pub(super) fn expression_is_one_plus_square(expression: &Expr, _variable: &Symbol) -> bool {
    match expression.view() {
        ExprView::Rational(value) => value.is_positive(),
        ExprView::Add(terms) if terms.len() == 2 => {
            let one = terms
                .iter()
                .any(|term| term.as_rational().is_some_and(|value| value.is_one()));
            let square = terms.iter().any(|term| match term.view() {
                ExprView::Pow { exponent, .. } => exponent == &BigInt::from(2),
                _ => false,
            });
            one && square
        }
        _ => false,
    }
}

pub(super) fn condition_is_proved(condition: &DomainCondition, variable: &Symbol) -> bool {
    match condition {
        DomainCondition::NonZero(expression) => {
            expression
                .as_rational()
                .is_some_and(|value| !value.is_zero())
                || expression_is_one_plus_square(expression, variable)
        }
        DomainCondition::Predicate { name, args }
            if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE && args.len() == 1 =>
        {
            args[0]
                .as_rational()
                .is_some_and(|value| value.is_positive())
                || expression_is_one_plus_square(&args[0], variable)
        }
        _ => false,
    }
}

pub(super) fn normalize_conditions(
    conditions: Vec<DomainCondition>,
    variable: &Symbol,
) -> Vec<DomainCondition> {
    let mut conditions = conditions
        .into_iter()
        .filter(|condition| !condition_is_proved(condition, variable))
        .collect::<BTreeSet<_>>();
    let positive_arguments = conditions
        .iter()
        .filter_map(|condition| match condition {
            DomainCondition::Predicate { name, args }
                if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE && args.len() == 1 =>
            {
                Some(args[0].clone())
            }
            _ => None,
        })
        .collect::<HashSet<_>>();
    conditions.retain(|condition| match condition {
        DomainCondition::NonZero(argument) => !positive_arguments.contains(argument),
        _ => true,
    });
    conditions.into_iter().collect()
}

pub(super) fn condition_is_declared(
    required: &DomainCondition,
    declared: &[DomainCondition],
) -> bool {
    implies_condition(declared, required) == DomainImplication::Implied
}

pub(super) fn collect_expression_conditions(
    expression: &Expr,
    limits: IntegrationReductionLimits,
) -> Result<BTreeSet<DomainCondition>, ReductionCheckError> {
    let mut requirements = BTreeSet::new();
    let mut pending = vec![expression.clone()];
    let mut seen = HashSet::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node.clone()) {
            continue;
        }
        if seen.len() > limits.max_expression_nodes {
            return Err(ReductionCheckError::ResourceExhausted(
                IntegrationReductionResource::ExpressionNodes,
            ));
        }
        requirements.extend(node.domain_conditions().iter().cloned());
        match node.view() {
            ExprView::Rational(_) | ExprView::Symbol(_) => {}
            ExprView::Add(children) | ExprView::Mul(children) => {
                pending.extend(children.iter().cloned())
            }
            ExprView::Pow { base, .. } | ExprView::RationalPow { base, .. } => {
                pending.push(base.clone())
            }
            ExprView::Function { function, args } => {
                if function.name() == "log" && args.len() == 1 {
                    requirements.insert(DomainCondition::predicate(
                        REAL_POSITIVE_DOMAIN_PREDICATE,
                        [args[0].clone()],
                    ));
                } else if function.name() == "log_abs" && args.len() == 1 {
                    requirements.insert(DomainCondition::NonZero(args[0].clone()));
                }
                pending.extend(args.iter().cloned());
            }
        }
        for condition in node.domain_conditions() {
            pending.extend(condition_arguments(std::slice::from_ref(condition)));
        }
    }
    Ok(requirements)
}

pub(super) fn condition_arguments(conditions: &[DomainCondition]) -> Vec<Expr> {
    conditions
        .iter()
        .flat_map(|condition| match condition {
            DomainCondition::NonZero(argument) => vec![argument.clone()],
            DomainCondition::Predicate { args, .. } => args.to_vec(),
        })
        .collect()
}
