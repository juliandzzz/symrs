//! Certifies punctured source-domain guards and classifies an exact jet.

use std::cmp::Ordering::{Equal, Greater, Less};
use std::collections::BTreeSet;

use crate::math::special::{erf::REAL_ERF_DOMAIN_PREDICATE, gamma::REAL_GAMMA_DOMAIN_PREDICATE};
use crate::math::{
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_NONNEGATIVE_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE, REAL_POWER_DOMAIN_PREDICATE,
    REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
};
use crate::{DomainCondition, Expr, ExprView, Symbol};

use super::super::super::transseries::Transmonomial as Scale;
use super::super::super::transseries::coefficient::{Coefficients, power_in_domain};
use super::super::super::transseries::evaluator::Evaluator;
use super::super::super::transseries::jet::Jet;
use super::{Failure, Proof, Result, Value};

pub(super) fn prove(
    evaluator: &mut Evaluator<'_>,
    coefficients: &Coefficients,
    expression: &Expr,
    variable: &Symbol,
    conditions: &[DomainCondition],
) -> Result<Proof> {
    let mut pending = conditions.iter().cloned().collect::<BTreeSet<_>>();
    let mut checked = BTreeSet::new();
    let mut unresolved = None;
    while let Some(condition) = pending.pop_first() {
        crate::check_cancelled().map_err(|_| Failure::ResourceLimit)?;
        if checked.contains(&condition) {
            continue;
        }
        evaluator.spend(1)?;
        let args = match &condition {
            DomainCondition::NonZero(argument) => std::slice::from_ref(argument),
            DomainCondition::Predicate { args, .. } => args.as_ref(),
        };
        for arg in args {
            pending.extend(
                arg.domain_conditions()
                    .iter()
                    .filter(|c| !checked.contains(*c))
                    .cloned(),
            );
        }
        checked.insert(condition.clone());
        match condition_holds(evaluator, coefficients, &condition) {
            Ok(true) => {}
            Ok(false) | Err(Failure::OutsideDomain) => return Ok(Proof::NoApproach(condition)),
            Err(Failure::NeedMoreTerms) if unresolved.is_none() => {
                unresolved = Some(Failure::NeedMoreTerms);
            }
            Err(Failure::Unknown) if !matches!(unresolved, Some(Failure::Unsupported)) => {
                unresolved = Some(Failure::Unknown);
            }
            Err(Failure::Unknown | Failure::NeedMoreTerms) => {}
            Err(Failure::Unsupported) => unresolved = Some(Failure::Unsupported),
            Err(Failure::ResourceLimit) => return Err(Failure::ResourceLimit),
        }
    }

    if let Some(failure) = unresolved {
        return Err(failure);
    }
    let (jet, exponential_argument) = evaluator.expand_for_limit(expression)?;
    let one = Scale::default();
    let leading = jet.terms.last_key_value();
    let value = match leading {
        Some((scale, coefficient)) if scale > &one => match coefficients.sign(coefficient)? {
            Greater => Value::PositiveInfinity,
            Less => Value::NegativeInfinity,
            Equal => return Err(Failure::Unknown),
        },
        Some((scale, coefficient)) if scale == &one => Value::Finite(coefficient.clone()),
        _ if jet.extent().is_none_or(|scale| scale < &one) => Value::Finite(Expr::integer(0)),
        _ => return Err(evaluator.undecided_expansion()),
    };
    if exponential_argument && matches!(value, Value::Finite(_)) {
        return Err(Failure::Unsupported);
    }
    let value = match value {
        Value::NegativeInfinity if exponential_argument => {
            Value::Finite(coefficients.restrict(Expr::integer(0)))
        }
        Value::Finite(value) => Value::Finite(coefficients.restrict(value)),
        value => value,
    };
    let t = Expr::symbol(variable.name());
    let (expanded_through, used_asymptotic_path) = evaluator.expansion_metadata();
    Ok(Proof::Limit {
        value,
        leading_term: leading
            .map(|(scale, coefficient)| Expr::mul([coefficient.clone(), scale.expression(&t)])),
        remainder_order: jet
            .terms
            .keys()
            .rev()
            .nth(1)
            .or(jet.remainder.as_ref())
            .map(|scale| scale.expression(&t)),
        expanded_through,
        checked_domain_conditions: checked.into_iter().collect(),
        used_asymptotic_path,
        exponential_argument,
    })
}

fn condition_holds(
    evaluator: &mut Evaluator<'_>,
    coefficients: &Coefficients,
    condition: &DomainCondition,
) -> Result<bool> {
    if coefficients.implies(condition) {
        return Ok(true);
    }
    let test_sign = |this: &mut Evaluator<'_>, expr: &Expr| {
        let jet = this.expand(expr)?;
        this.sign(&jet)
    };
    match condition {
        DomainCondition::NonZero(argument) => certify_nonzero(evaluator, coefficients, argument),
        DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
            (REAL_POSITIVE_DOMAIN_PREDICATE, [base]) => Ok(test_sign(evaluator, base)? == Greater),
            (REAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                evaluator.expand(exponent)?;
                Ok(test_sign(evaluator, base)? == Greater)
            }
            (
                REAL_NONNEGATIVE_DOMAIN_PREDICATE | RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                [base],
            ) => Ok(test_sign(evaluator, base)? != Less),
            (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                let exponent = exponent.as_rational().ok_or(Failure::Unsupported)?;
                Ok(power_in_domain(test_sign(evaluator, base)?, exponent))
            }
            (REAL_ERF_DOMAIN_PREDICATE, [argument]) => {
                evaluator.expand(argument)?;
                Ok(true)
            }
            (REAL_GAMMA_DOMAIN_PREDICATE, [argument]) => {
                if test_sign(evaluator, argument)? == Greater {
                    Ok(true)
                } else {
                    Err(Failure::Unsupported)
                }
            }
            _ => Err(Failure::Unsupported),
        },
    }
}

fn certify_nonzero(
    evaluator: &mut Evaluator<'_>,
    coefficients: &Coefficients,
    expression: &Expr,
) -> Result<bool> {
    match expression.view() {
        ExprView::Mul(factors) => {
            for factor in factors {
                crate::check_cancelled().map_err(|_| Failure::ResourceLimit)?;
                if !certify_nonzero(evaluator, coefficients, factor)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        ExprView::Function {
            function,
            args: [input],
        } if function.name() == "exp" => {
            evaluator.expand(input)?;
            Ok(true)
        }
        ExprView::Function {
            function,
            args: [input],
        } if matches!(function.name(), "gamma" | "Gamma") => {
            let jet = evaluator.expand(input)?;
            if evaluator.sign(&jet)? != Greater {
                return Err(Failure::Unsupported);
            }
            Ok(true)
        }
        _ => jet_nonzero(&evaluator.expand(expression)?, coefficients),
    }
}

fn jet_nonzero(jet: &Jet, coefficients: &Coefficients) -> Result<bool> {
    if jet.leading()?.is_none() {
        return Ok(false);
    }
    for coefficient in jet.terms.values().rev() {
        crate::check_cancelled().map_err(|_| Failure::ResourceLimit)?;
        if matches!(coefficients.nonzero(coefficient), Ok(true)) {
            return Ok(true);
        }
    }
    Err(Failure::Unknown)
}
