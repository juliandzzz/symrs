use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::BinaryPrecision;
use symrs_algebra::ball::enclose_expr;
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprView};

use crate::math::primitives::domain_predicates::{
    LAMBERT_BRANCH, LOG_RANGE, SQRT_RANGE, ZERO_VALUE,
};
use crate::math::{
    Assumptions, PredicateDecision, REAL_POSITIVE_DOMAIN_PREDICATE, REAL_POWER_DOMAIN_PREDICATE,
    REAL_PRODUCT_LOG_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE, complex_im,
    complex_re, exact_equal, exact_greater_than, exact_less_than,
};

pub(super) fn compare(left: &Expr, right: &Expr) -> Option<Ordering> {
    if let (Some(left), Some(right)) = (left.as_rational(), right.as_rational()) {
        return Some(left.cmp(right));
    }
    if left == right || exact_equal(left, right) == PredicateDecision::True {
        return Some(Ordering::Equal);
    }
    if exact_less_than(left, right) == PredicateDecision::True {
        return Some(Ordering::Less);
    }
    if exact_greater_than(left, right) == PredicateDecision::True {
        return Some(Ordering::Greater);
    }
    let precision = BinaryPrecision::new(96).ok()?;
    let difference = enclose_expr(&subtract(left.clone(), right.clone()), precision).ok()?;
    if difference.is_strictly_positive() {
        Some(Ordering::Greater)
    } else if difference.is_strictly_negative() {
        Some(Ordering::Less)
    } else {
        None
    }
}

pub(super) fn sign(value: &Expr) -> Option<Ordering> {
    compare(value, &Expr::integer(0))
}

/// Distinguish zero from a nonzero complex value without ordering the complex plane.
pub(super) fn zero_test(value: &Expr) -> Option<bool> {
    if let Some(order) = sign(value) {
        return Some(order == Ordering::Equal);
    }
    let re = sign(&complex_re(value, None));
    let im = sign(&complex_im(value, None));
    match (re, im) {
        (Some(Ordering::Equal), Some(Ordering::Equal)) => Some(true),
        (Some(Ordering::Less | Ordering::Greater), _)
        | (_, Some(Ordering::Less | Ordering::Greater)) => Some(false),
        _ => None,
    }
}

pub(super) fn condition_truth(condition: &DomainCondition) -> Option<bool> {
    match Assumptions::new().decide_domain_condition(condition) {
        PredicateDecision::True => return Some(true),
        PredicateDecision::False => return Some(false),
        PredicateDecision::Unknown => {}
    }
    match condition {
        DomainCondition::NonZero(value) => Some(!zero_test(value)?),
        DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
            (REAL_POSITIVE_DOMAIN_PREDICATE | "real.positive", [value]) => {
                Some(sign(value)? == Ordering::Greater)
            }
            ("symrs::math::real_nonnegative" | "real.nonnegative", [value]) => {
                Some(sign(value)? != Ordering::Less)
            }
            ("real.negative", [value]) => Some(sign(value)? == Ordering::Less),
            ("real.nonpositive", [value]) => Some(sign(value)? != Ordering::Greater),
            (name, [base, exponent]) if name == REAL_RATIONAL_POWER_DOMAIN_PREDICATE => {
                let exp = exponent.as_rational()?;
                let base_sign = sign(base)?;
                let denom_even = (exp.denom() % num_bigint::BigInt::from(2u8)).is_zero();
                let invalid = (base_sign == Ordering::Equal && !exp.numer().is_positive())
                    || (base_sign == Ordering::Less && denom_even);
                Some(!invalid)
            }
            (REAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                if sign(base)? != Ordering::Greater {
                    Some(false)
                } else {
                    reality(exponent)
                }
            }
            (REAL_PRODUCT_LOG_DOMAIN_PREDICATE, [argument]) => {
                Some(compare(argument, &negate(exp(Expr::integer(-1))))? != Ordering::Less)
            }
            (LOG_RANGE, [value]) => {
                let pi = Expr::exact_constant(ExactConstant::Pi);
                let im = imaginary_part(value);
                Some(
                    compare(&im, &negate(pi.clone()))? == Ordering::Greater
                        && compare(&im, &pi)? != Ordering::Greater,
                )
            }
            (SQRT_RANGE, [value]) => match sign(&complex_re(value, None))? {
                Ordering::Greater => Some(true),
                Ordering::Less => Some(false),
                Ordering::Equal => Some(sign(&complex_im(value, None))? != Ordering::Less),
            },
            (LAMBERT_BRANCH, [index, argument]) => match (zero_test(index), zero_test(argument)) {
                (Some(true), _) | (_, Some(false)) => Some(true),
                (Some(false), Some(true)) => Some(false),
                _ => None,
            },
            (ZERO_VALUE, [value]) => zero_test(value),
            (super::REAL_VALUE_PREDICATE, [argument]) => reality(argument),
            _ => None,
        },
    }
}

/// Project a principal logarithm only after its operand is specialized.
fn imaginary_part(value: &Expr) -> Expr {
    if reality(value) == Some(true) {
        return Expr::integer(0);
    }
    match value.view() {
        ExprView::Add(terms) => Expr::add(terms.iter().map(imaginary_part)),
        ExprView::Mul(factors) => {
            let (real, rest): (Vec<_>, Vec<_>) =
                factors.iter().partition(|f| reality(f) == Some(true));
            if let [other] = rest.as_slice() {
                return Expr::mul(real.into_iter().cloned().chain([imaginary_part(other)]));
            }
            complex_im(value, None)
        }
        ExprView::Function {
            function,
            args: [arg],
        } if function.name() == "log" && reality(arg) == Some(true) => match sign(arg) {
            Some(Ordering::Less) => Expr::exact_constant(ExactConstant::Pi),
            Some(Ordering::Greater) => Expr::integer(0),
            _ => complex_im(value, None),
        },
        _ => complex_im(value, None),
    }
}

pub(super) fn negate(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}

pub(super) fn subtract(left: Expr, right: Expr) -> Expr {
    Expr::add([left, negate(right)])
}

pub(super) fn divide(numerator: Expr, nonzero_denominator: &Expr) -> Expr {
    Expr::mul([
        numerator,
        Expr::pow(nonzero_denominator.clone(), -1).expect("nonzero denominator"),
    ])
}

pub(super) fn product_power(base: Expr, exponent: usize) -> Expr {
    assert!(
        exponent > 0,
        "zero powers are not passed to this constructor"
    );
    Expr::pow(base, exponent).expect("positive integer power")
}

pub(super) fn exp(argument: Expr) -> Expr {
    if is_zero(&argument) {
        Expr::integer(1).with_conditions(argument.domain_conditions().iter().cloned())
    } else {
        Expr::apply("exp", [argument])
    }
}

pub(super) fn log(argument: Expr) -> Expr {
    let value = match argument.view() {
        ExprView::Rational(r) if r.is_one() => Expr::integer(0),
        ExprView::Function { function, args: [] }
            if function.name() == ExactConstant::EulerNumber.name() =>
        {
            Expr::integer(1)
        }
        ExprView::Function {
            function,
            args: [inner],
        } if function.name() == "exp" => inner.clone(),
        _ => return Expr::apply("log", [argument]),
    };
    value.with_conditions(argument.domain_conditions().iter().cloned())
}

pub(super) fn is_zero(value: &Expr) -> bool {
    value.as_rational().is_some_and(Zero::is_zero)
}

/// Proves realness (or nonrealness) of value forms without guessing opaque branches.
pub(super) fn reality(value: &Expr) -> Option<bool> {
    reality_at(value, 0, &mut 128)
}

fn reality_at(value: &Expr, depth: usize, fuel: &mut usize) -> Option<bool> {
    *fuel = fuel.checked_sub(1)?;
    if depth > 32 {
        return None;
    }
    let mut child = |value| reality_at(value, depth + 1, fuel);
    match value.view() {
        ExprView::Rational(_) => Some(true),
        ExprView::Symbol(_) => None,
        ExprView::Add(terms) => {
            let mut nonreal = 0;
            for term in terms {
                nonreal += usize::from(!child(term)?);
            }
            match nonreal {
                0 => Some(true),
                1 => Some(false),
                _ => None,
            }
        }
        ExprView::Mul(factors) => {
            let mut nonreal = 0;
            let mut all_nonzero = true;
            for factor in factors {
                if child(factor)? {
                    match sign(factor) {
                        Some(Ordering::Equal) => return Some(true),
                        Some(_) => {}
                        None => all_nonzero = false,
                    }
                } else {
                    nonreal += 1;
                }
            }
            match nonreal {
                0 => Some(true),
                1 if all_nonzero => Some(false),
                _ => None,
            }
        }
        ExprView::Pow { base, .. } => child(base)?.then_some(true),
        ExprView::RationalPow { base, exponent } => {
            if !child(base)? {
                return None;
            }
            if (exponent.denom() % 2_i32).is_one() {
                Some(true)
            } else {
                Some(sign(base)? != Ordering::Less)
            }
        }
        ExprView::Function { function, args } => match (function.name(), args) {
            ("E" | "Pi", []) => Some(true),
            ("I", []) => Some(false),
            ("exp" | "sin" | "cos" | "sinh" | "cosh" | "tanh" | "ArcSinh" | "ArcTan", [arg]) => {
                child(arg)?.then_some(true)
            }
            ("log", [arg]) if child(arg)? && sign(arg)? == Ordering::Greater => Some(true),
            ("ArcSin" | "ArcCos" | "ArcTanh", [arg]) if child(arg)? => {
                let range = compare(&product_power(arg.clone(), 2), &Expr::integer(1))?;
                Some(
                    range == Ordering::Less
                        || (range == Ordering::Equal && function.name() != "ArcTanh"),
                )
            }
            ("ArcCosh", [arg]) if child(arg)? => {
                Some(compare(arg, &Expr::integer(1))? != Ordering::Less)
            }
            ("ProductLog", [arg]) if child(arg)? => {
                Some(compare(arg, &negate(exp(Expr::integer(-1))))? != Ordering::Less)
            }
            ("ProductLog", [branch, arg])
                if child(arg)?
                    && branch
                        .as_rational()
                        .is_some_and(|n| n == &BigRational::from_integer((-1).into())) =>
            {
                Some(
                    sign(arg)? == Ordering::Less
                        && compare(arg, &negate(exp(Expr::integer(-1))))? != Ordering::Less,
                )
            }
            ("principal_power", [base, exponent]) if child(base)? => {
                let exponent = exponent.as_rational()?;
                match sign(base)? {
                    Ordering::Greater => Some(true),
                    Ordering::Less => Some(exponent.is_integer()),
                    Ordering::Equal => None,
                }
            }
            _ => None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comparisons_certify_strict_signs_but_not_overlapping_or_nonreal_values() {
        let two = Expr::integer(2);
        for head in ["Log", "Ln"] {
            let logarithm = Expr::apply(head, [two.clone()]);
            assert_eq!(
                compare(&logarithm, &Expr::rational(7, 10).unwrap()),
                Some(Ordering::Less)
            );
        }
        let exponential = Expr::apply("Exp", [Expr::integer(1)]);
        assert_eq!(compare(&exponential, &two), Some(Ordering::Greater));
        let fifth_root = |n| {
            Expr::apply(
                "principal_power",
                [Expr::integer(n), Expr::rational(1, 5).unwrap()],
            )
        };
        assert_eq!(compare(&fifth_root(31), &two), Some(Ordering::Less));
        assert_eq!(compare(&fifth_root(33), &two), Some(Ordering::Greater));
        assert_eq!(compare(&fifth_root(-2), &two), None);
        let tiny = Expr::rational(1, 1_u128 << 120).unwrap();
        let near = Expr::apply("log", [Expr::integer(1) + &tiny]);
        assert_eq!(compare(&near, &tiny), None);
        assert_eq!(compare(&Expr::symbol("t"), &two), None);
    }
}
