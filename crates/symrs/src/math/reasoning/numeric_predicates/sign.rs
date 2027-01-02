use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};

use crate::math::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::{DomainCondition, Expr, ExprView};

use super::value::{exact_rational_value, same_rational_function_value};
use super::{MAX_EXPRESSION_DEPTH, MAX_EXPRESSION_NODES};

pub(super) const NEGATIVE_SIGN: u8 = 0b001;
pub(super) const ZERO_SIGN: u8 = 0b010;
pub(super) const POSITIVE_SIGN: u8 = 0b100;
const NONZERO_SIGNS: u8 = NEGATIVE_SIGN | POSITIVE_SIGN;
const NONNEGATIVE_SIGNS: u8 = ZERO_SIGN | POSITIVE_SIGN;
const NONPOSITIVE_SIGNS: u8 = NEGATIVE_SIGN | ZERO_SIGN;
const ALL_SIGNS: u8 = NEGATIVE_SIGN | ZERO_SIGN | POSITIVE_SIGN;

/// Returns the exact set of possible real signs established by supported
/// arithmetic and elementary identities. The bit layout matches the internal
/// sign masks used by the assumption environment.
pub(crate) fn exact_sign_mask(value: &Expr) -> u8 {
    let rational_value = exact_rational_value(value);
    if rational_value.is_none()
        && (value.node_count() > MAX_EXPRESSION_NODES || contains_imaginary_unit(value))
    {
        return ALL_SIGNS;
    }
    let inferred = rational_value
        .as_ref()
        .map_or_else(|| exact_sign_mask_bounded(value, 0), rational_sign_mask);
    constrain_by_domain_conditions(value, inferred)
}

/// Reports whether an expression contains no explicit imaginary-unit head.
/// Sign inference is real-valued and must fail closed on known complex forms.
pub(crate) fn is_real_expression(value: &Expr) -> bool {
    !contains_imaginary_unit(value)
}

fn exact_sign_mask_bounded(value: &Expr, depth: usize) -> u8 {
    if depth > MAX_EXPRESSION_DEPTH {
        return ALL_SIGNS;
    }
    if let Some(value) = value.as_rational() {
        return rational_sign_mask(value);
    }
    let inferred = match value.view() {
        ExprView::Rational(_) => ALL_SIGNS,
        ExprView::Symbol(_) => ALL_SIGNS,
        ExprView::Add(terms) => sum_sign_masks(
            terms
                .iter()
                .map(|term| exact_sign_mask_bounded(term, depth + 1)),
        ),
        ExprView::Mul(factors) => factors.iter().fold(POSITIVE_SIGN, |signs, factor| {
            multiply_sign_masks(signs, exact_sign_mask_bounded(factor, depth + 1))
        }),
        ExprView::Pow { base, exponent } => {
            integer_power_sign_mask(exact_sign_mask_bounded(base, depth + 1), exponent)
        }
        ExprView::RationalPow { base, exponent } => {
            rational_power_sign_mask(exact_sign_mask_bounded(base, depth + 1), exponent)
        }
        ExprView::Function { function, args } => match (function.name(), args) {
            ("Pi" | "E", []) => POSITIVE_SIGN,
            ("exp" | "Exp" | "cosh" | "Cosh", [_]) => POSITIVE_SIGN,
            ("sinh" | "Sinh" | "tanh" | "Tanh", [argument]) => {
                exact_sign_mask_bounded(argument, depth + 1)
            }
            ("sin" | "Sin" | "tan" | "Tan", [argument])
                if argument.as_rational().is_some_and(Zero::is_zero) =>
            {
                ZERO_SIGN
            }
            ("cos" | "Cos", [argument]) if argument.as_rational().is_some_and(Zero::is_zero) => {
                POSITIVE_SIGN
            }
            ("abs" | "Abs", [argument]) => {
                let argument_signs = exact_sign_mask_bounded(argument, depth + 1);
                if argument_signs & NONZERO_SIGNS == 0 {
                    ZERO_SIGN
                } else if argument_signs & ZERO_SIGN == 0 {
                    POSITIVE_SIGN
                } else {
                    NONNEGATIVE_SIGNS
                }
            }
            _ => ALL_SIGNS,
        },
    };
    constrain_by_domain_conditions(value, inferred)
}

fn constrain_by_domain_conditions(value: &Expr, mut signs: u8) -> u8 {
    if has_real_positive_guard(value) {
        signs &= POSITIVE_SIGN;
    }
    if let Some(constraint) = explicit_domain_sign_mask(value) {
        signs &= constraint;
    }
    signs
}

fn rational_sign_mask(value: &BigRational) -> u8 {
    match value.cmp(&BigRational::zero()) {
        Ordering::Less => NEGATIVE_SIGN,
        Ordering::Equal => ZERO_SIGN,
        Ordering::Greater => POSITIVE_SIGN,
    }
}

fn explicit_domain_sign_mask(value: &Expr) -> Option<u8> {
    let mut signs = ALL_SIGNS;
    let mut recognized = false;
    for condition in value.domain_conditions() {
        let constraint = match condition {
            DomainCondition::NonZero(argument) if argument == value => Some(NONZERO_SIGNS),
            DomainCondition::Predicate { name, args } if args.len() == 1 && args[0] == *value => {
                match name.as_ref() {
                    "real.positive" => Some(POSITIVE_SIGN),
                    "real.nonnegative" => Some(NONNEGATIVE_SIGNS),
                    "real.negative" => Some(NEGATIVE_SIGN),
                    "real.nonpositive" => Some(NONPOSITIVE_SIGNS),
                    "real.zero" => Some(ZERO_SIGN),
                    "real.nonzero" => Some(NONZERO_SIGNS),
                    _ => None,
                }
            }
            _ => None,
        };
        if let Some(constraint) = constraint {
            signs &= constraint;
            recognized = true;
        }
    }
    recognized.then_some(signs)
}

pub(crate) fn sum_sign_masks(terms: impl IntoIterator<Item = u8>) -> u8 {
    let mut any = false;
    let mut all_nonnegative = true;
    let mut all_nonpositive = true;
    let mut definitely_positive = false;
    let mut definitely_negative = false;
    let mut all_zero = true;
    for signs in terms {
        any = true;
        all_nonnegative &= signs != 0 && signs & !NONNEGATIVE_SIGNS == 0;
        all_nonpositive &= signs != 0 && signs & !NONPOSITIVE_SIGNS == 0;
        definitely_positive |= signs == POSITIVE_SIGN;
        definitely_negative |= signs == NEGATIVE_SIGN;
        all_zero &= signs == ZERO_SIGN;
    }
    if !any || all_zero {
        ZERO_SIGN
    } else if all_nonnegative {
        if definitely_positive {
            POSITIVE_SIGN
        } else {
            NONNEGATIVE_SIGNS
        }
    } else if all_nonpositive {
        if definitely_negative {
            NEGATIVE_SIGN
        } else {
            NONPOSITIVE_SIGNS
        }
    } else {
        ALL_SIGNS
    }
}

pub(crate) fn multiply_sign_masks(left: u8, right: u8) -> u8 {
    let signs = [NEGATIVE_SIGN, ZERO_SIGN, POSITIVE_SIGN];
    let mut result = 0;
    for left_sign in signs.into_iter().filter(|sign| left & sign != 0) {
        for right_sign in signs.into_iter().filter(|sign| right & sign != 0) {
            result |= match (left_sign, right_sign) {
                (ZERO_SIGN, _) | (_, ZERO_SIGN) => ZERO_SIGN,
                (NEGATIVE_SIGN, NEGATIVE_SIGN) | (POSITIVE_SIGN, POSITIVE_SIGN) => POSITIVE_SIGN,
                _ => NEGATIVE_SIGN,
            };
        }
    }
    result
}

pub(crate) fn integer_power_sign_mask(base_signs: u8, exponent: &BigInt) -> u8 {
    if exponent.is_zero() {
        return POSITIVE_SIGN;
    }
    let is_even = (exponent.clone() % BigInt::from(2u8)).is_zero();
    if is_even {
        if exponent.is_negative() {
            if base_signs == ZERO_SIGN {
                0
            } else {
                POSITIVE_SIGN
            }
        } else if base_signs == ZERO_SIGN {
            ZERO_SIGN
        } else if base_signs & ZERO_SIGN == 0 {
            POSITIVE_SIGN
        } else {
            NONNEGATIVE_SIGNS
        }
    } else if exponent.is_negative() {
        base_signs & NONZERO_SIGNS
    } else {
        base_signs
    }
}

pub(crate) fn rational_power_sign_mask(base_signs: u8, exponent: &BigRational) -> u8 {
    let numerator = exponent.numer();
    let denominator = exponent.denom();
    let numerator_even = (numerator.clone() % BigInt::from(2u8)).is_zero();
    let denominator_even = (denominator.clone() % BigInt::from(2u8)).is_zero();
    let exponent_negative = numerator.is_negative();
    if denominator_even || numerator_even {
        if exponent_negative {
            if base_signs == ZERO_SIGN {
                0
            } else {
                POSITIVE_SIGN
            }
        } else if base_signs == ZERO_SIGN {
            ZERO_SIGN
        } else if base_signs & ZERO_SIGN == 0 {
            POSITIVE_SIGN
        } else {
            NONNEGATIVE_SIGNS
        }
    } else if exponent_negative {
        base_signs & NONZERO_SIGNS
    } else {
        base_signs
    }
}

pub(super) fn contains_imaginary_unit(value: &Expr) -> bool {
    let mut contains = false;
    value.visit_unique(|node| {
        if matches!(node.view(), ExprView::Function { function, args } if function.name() == "I" && args.is_empty()) {
            contains = true;
        }
    });
    contains
}

pub(super) fn known_sign(value: &Expr) -> Option<Ordering> {
    match exact_sign_mask(value) {
        NEGATIVE_SIGN => Some(Ordering::Less),
        ZERO_SIGN => Some(Ordering::Equal),
        POSITIVE_SIGN => Some(Ordering::Greater),
        _ => None,
    }
}

fn has_real_positive_guard(value: &Expr) -> bool {
    value
        .domain_conditions()
        .iter()
        .any(|condition| match condition {
            DomainCondition::Predicate { name, args }
                if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE && args.len() == 1 =>
            {
                same_rational_function_value(&args[0], value).unwrap_or(false)
            }
            _ => false,
        })
}

pub(super) fn explicitly_nonzero(value: &Expr) -> bool {
    if exact_rational_value(value).is_some_and(|value| !value.is_zero())
        || has_real_positive_guard(value)
    {
        return true;
    }
    value
        .domain_conditions()
        .iter()
        .any(|condition| match condition {
            DomainCondition::NonZero(argument) => {
                same_rational_function_value(argument, value).unwrap_or(false)
            }
            _ => false,
        })
}

pub(super) fn is_exact_zero(value: &Expr) -> bool {
    exact_rational_value(value).is_some_and(|value| value.is_zero())
}
