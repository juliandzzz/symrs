use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive};

use crate::math::{Assumptions, Predicate};
use crate::{DomainCondition, Expr, ExprView, Polynomial, Symbol};

use super::{SolveSetLimits, SolveSetResource, SolveSetUnsupported};

pub(super) fn source_domain_expressions(
    expressions: &[Expr],
) -> Result<Vec<Expr>, SolveSetUnsupported> {
    let mut conditions = Vec::new();
    for expression in expressions {
        for condition in expression.domain_conditions() {
            match condition {
                DomainCondition::NonZero(argument) => {
                    insert_unique(&mut conditions, argument.clone());
                }
                DomainCondition::Predicate { .. } => {}
            }
        }
    }
    Ok(conditions)
}

pub(super) fn source_domain_conditions(expressions: &[Expr]) -> Vec<DomainCondition> {
    let mut conditions = Vec::new();
    for expression in expressions {
        for condition in expression.domain_conditions() {
            if matches!(condition, DomainCondition::Predicate { .. }) {
                insert_unique(&mut conditions, condition.clone());
            }
        }
    }
    conditions
}

pub(super) fn contains_function(expression: &Expr) -> bool {
    let mut found = false;
    expression.visit_unique(|node| found |= matches!(node.view(), ExprView::Function { .. }));
    found
}

pub(super) fn check_input_rationals(
    expression: &Expr,
    limits: SolveSetLimits,
) -> Option<SolveSetResource> {
    let mut exceeded = None;
    expression.visit_unique(|node| {
        if let ExprView::Rational(value) = node.view()
            && (value.numer().bits() > limits.max_coefficient_bits
                || value.denom().bits() > limits.max_coefficient_bits)
        {
            exceeded = Some(SolveSetResource::CoefficientBits {
                limit: limits.max_coefficient_bits,
            });
        }
    });
    exceeded
}

pub(super) fn contains_rational_power(expression: &Expr) -> bool {
    let mut found = false;
    expression.visit_unique(|node| {
        found |= matches!(node.view(), ExprView::RationalPow { base, .. } if base.as_rational().is_none());
    });
    found
}

pub(super) fn conservative_degree(
    expression: &Expr,
    maximum: usize,
) -> Result<usize, SolveSetResource> {
    let degree = match expression.view() {
        ExprView::Rational(_) => 0,
        ExprView::Symbol(_) => 1,
        ExprView::Add(terms) => {
            let mut degree = 0;
            for term in terms {
                degree = degree.max(conservative_degree(term, maximum)?);
            }
            degree
        }
        ExprView::Mul(factors) => {
            let mut degree = 0usize;
            for factor in factors {
                degree = degree.saturating_add(conservative_degree(factor, maximum)?);
                if degree > maximum {
                    return Err(SolveSetResource::Degree { limit: maximum });
                }
            }
            degree
        }
        ExprView::Pow { base, exponent } => {
            let power = exponent
                .abs()
                .to_usize()
                .ok_or(SolveSetResource::Degree { limit: maximum })?;
            let degree = conservative_degree(base, maximum)?.saturating_mul(power);
            if degree > maximum {
                return Err(SolveSetResource::Degree { limit: maximum });
            }
            degree
        }
        ExprView::RationalPow { base, .. } if base.as_rational().is_some() => 0,
        ExprView::RationalPow { .. } => {
            return Err(SolveSetResource::Degree { limit: maximum });
        }
        ExprView::Function { .. } => 0,
    };
    if degree > maximum {
        Err(SolveSetResource::Degree { limit: maximum })
    } else {
        Ok(degree)
    }
}

pub(super) fn check_polynomial_bounds(
    polynomial: &Polynomial,
    limits: SolveSetLimits,
) -> Option<SolveSetResource> {
    if polynomial.term_count() > limits.max_terms {
        return Some(SolveSetResource::Terms {
            limit: limits.max_terms,
        });
    }
    for (_, coefficient) in polynomial.terms() {
        if coefficient.numer().bits() > limits.max_coefficient_bits
            || coefficient.denom().bits() > limits.max_coefficient_bits
        {
            return Some(SolveSetResource::CoefficientBits {
                limit: limits.max_coefficient_bits,
            });
        }
    }
    let degree = polynomial
        .terms()
        .map(|(powers, _)| powers.iter().map(|power| *power as usize).sum::<usize>())
        .max()
        .unwrap_or(0);
    if degree > limits.max_degree {
        Some(SolveSetResource::Degree {
            limit: limits.max_degree,
        })
    } else {
        None
    }
}

pub(super) fn variable_degree(polynomial: &Polynomial, variable: &Symbol) -> usize {
    let Some(index) = polynomial
        .variables()
        .iter()
        .position(|candidate| candidate == variable)
    else {
        return 0;
    };
    polynomial
        .terms()
        .map(|(powers, _)| powers[index] as usize)
        .max()
        .unwrap_or(0)
}

pub(super) fn is_nonzero_constant(polynomial: &Polynomial) -> bool {
    !polynomial.is_zero() && polynomial.variables().is_empty()
}

pub(super) fn polynomial_is_one(polynomial: &Polynomial) -> bool {
    polynomial.variables().is_empty()
        && polynomial.term_count() == 1
        && polynomial.terms().any(|(powers, coefficient)| {
            powers.is_empty()
                && coefficient.numer() == &BigInt::from(1)
                && coefficient.denom() == &BigInt::from(1)
        })
}

pub(super) fn insert_unique<T: PartialEq>(values: &mut Vec<T>, value: T) {
    if !values.contains(&value) {
        values.push(value);
    }
}

pub(super) fn push_unique(values: &mut Vec<Predicate>, value: Predicate) {
    insert_unique(values, value);
}

pub(super) fn assumptions_as_conditions(assumptions: &Assumptions) -> Vec<Predicate> {
    assumptions
        .facts()
        .map(|(predicate, holds)| {
            if holds {
                predicate.clone()
            } else {
                predicate.complement()
            }
        })
        .collect()
}
