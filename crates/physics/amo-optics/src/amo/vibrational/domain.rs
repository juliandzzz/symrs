//! Domain handling shared by the external formula boundaries.

use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::math::{
    PredicateDecision, RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    REAL_RATIONAL_POWER_DOMAIN_PREDICATE, evaluate_real_algebraic_expression, exact_equal,
    exact_greater_than, is_exact_nonreal_gaussian,
};
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprView};

use super::{Result, VibrationalError};

/// A premise, not a proof: its argument must be a defined, finite real value.
const FINITE_REAL: &str = "symrs_amo_optics::vibrational::finite_real";

pub(super) fn real(value: &Expr, label: &'static str) -> Result<Expr> {
    if is_exact_nonreal_gaussian(value) {
        return Err(VibrationalError::InvalidInput(label));
    }
    let bare = value.without_conditions();
    let known = is_proven_algebraic(&bare)
        || sign(&bare).is_some()
        || matches!(bare.view(), ExprView::Function { function, args }
            if args.is_empty() && matches!(ExactConstant::from_name(function.name()),
                Some(ExactConstant::Pi | ExactConstant::EulerNumber)));
    Ok(if known {
        value.clone()
    } else {
        value.with_domain_condition(DomainCondition::predicate(FINITE_REAL, [bare]))
    })
}

pub(super) fn positive(value: &Expr, label: &'static str) -> Result<Expr> {
    constrained_sign(value, label, false)
}

pub(super) fn nonnegative(value: &Expr, label: &'static str) -> Result<Expr> {
    constrained_sign(value, label, true)
}

fn constrained_sign(value: &Expr, label: &'static str, allow_zero: bool) -> Result<Expr> {
    let bare = value.without_conditions();
    match sign(&bare) {
        Some(Ordering::Greater) => Ok(value.clone()),
        Some(Ordering::Equal) if allow_zero => Ok(value.clone()),
        Some(_) => Err(VibrationalError::InvalidInput(label)),
        None if is_exact_nonreal_gaussian(&bare) => Err(VibrationalError::InvalidInput(label)),
        None => Ok(value.with_domain_condition(DomainCondition::predicate(
            if allow_zero {
                RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE
            } else {
                REAL_POSITIVE_DOMAIN_PREDICATE
            },
            [bare],
        ))),
    }
}

pub(super) fn sign(value: &Expr) -> Option<Ordering> {
    if let Some(value) = value.as_rational() {
        return Some(value.cmp(&BigRational::zero()));
    }
    let zero = Expr::integer(0);
    if exact_greater_than(value, &zero) == PredicateDecision::True {
        Some(Ordering::Greater)
    } else if exact_greater_than(&zero, value) == PredicateDecision::True {
        Some(Ordering::Less)
    } else if exact_equal(value, &zero) == PredicateDecision::True {
        Some(Ordering::Equal)
    } else {
        let value = evaluate_real_algebraic_expression(value).ok()?;
        value
            .compare_rational_with_limits(&BigRational::zero(), Default::default())
            .ok()
    }
}

pub(super) fn sqrt(value: Expr) -> Result<Expr> {
    Ok(Expr::pow_rational(
        value,
        BigRational::new(1.into(), 2.into()),
    )?)
}

pub(super) fn pi() -> Expr {
    Expr::exact_constant(ExactConstant::Pi)
}

pub(super) fn require_positive_rational(value: &BigRational, label: &'static str) -> Result<()> {
    if value.denom().is_positive() && value.is_positive() {
        Ok(())
    } else {
        Err(VibrationalError::InvalidInput(label))
    }
}

/// Discharges only recognizably true guards, errors on known violations, retains all others.
pub(super) fn check_guards(expr: Expr) -> Result<Expr> {
    let mut remaining = Vec::new();
    for guard in expr.domain_conditions() {
        let satisfied = match guard {
            DomainCondition::NonZero(x) => {
                sign(&x.without_conditions()).map(|s| s != Ordering::Equal)
            }
            DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                (FINITE_REAL, [x]) => {
                    match real(&x.without_conditions(), "nonreal substituted value") {
                        Ok(value) if value.domain_conditions().is_empty() => Some(true),
                        Ok(_) => None,
                        Err(error) => return Err(error),
                    }
                }
                (REAL_POSITIVE_DOMAIN_PREDICATE, [x]) => {
                    sign(&x.without_conditions()).map(|s| s == Ordering::Greater)
                }
                (RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [x]) => {
                    sign(&x.without_conditions()).map(|s| s != Ordering::Less)
                }
                (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                    exponent.as_rational().and_then(|exponent| {
                        match Expr::pow_rational(base.without_conditions(), exponent.clone()) {
                            Ok(power) if is_proven_algebraic(&power) => Some(true),
                            Ok(_) => None,
                            Err(_) => Some(false),
                        }
                    })
                }
                _ => None,
            },
        };
        match satisfied {
            Some(false) => {
                return Err(VibrationalError::InvalidInput("expression domain violated"));
            }
            Some(true) => {}
            None => remaining.push(guard.clone()),
        }
    }
    Ok(expr.without_conditions().with_conditions(remaining))
}

fn is_proven_algebraic(value: &Expr) -> bool {
    value.as_rational().is_some() || evaluate_real_algebraic_expression(value).is_ok()
}
