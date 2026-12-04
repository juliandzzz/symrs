use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprView};

use crate::math::{
    Assumptions, PredicateDecision, REAL_POSITIVE_DOMAIN_PREDICATE, REAL_POWER_DOMAIN_PREDICATE,
    REAL_PRODUCT_LOG_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE, exact_equal,
    exact_greater_than, exact_less_than,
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
    let difference = bounds(&subtract(left.clone(), right.clone()), 0, &mut 128)?;
    if difference.lo.is_positive() {
        Some(Ordering::Greater)
    } else if difference.hi.is_negative() {
        Some(Ordering::Less)
    } else {
        None
    }
}

pub(super) fn sign(value: &Expr) -> Option<Ordering> {
    compare(value, &Expr::integer(0))
}

pub(super) fn condition_truth(condition: &DomainCondition) -> Option<bool> {
    match Assumptions::new().decide_domain_condition(condition) {
        PredicateDecision::True => return Some(true),
        PredicateDecision::False => return Some(false),
        PredicateDecision::Unknown => {}
    }
    match condition {
        DomainCondition::NonZero(value) => Some(sign(value)? != Ordering::Equal),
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
            (super::REAL_VALUE_PREDICATE, [argument]) => reality(argument),
            _ => None,
        },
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

struct Bounds {
    lo: BigRational,
    hi: BigRational,
}

impl Bounds {
    fn point(value: BigRational) -> Self {
        Self {
            lo: value.clone(),
            hi: value,
        }
    }

    fn enclosing(lo: BigRational, hi: BigRational) -> Self {
        let scale = BigRational::from_integer(1u128.checked_shl(72).expect("valid scale").into());
        Self {
            lo: (lo * &scale).floor() / &scale,
            hi: (hi * &scale).ceil() / &scale,
        }
    }

    fn multiply(self, other: Self) -> Self {
        let products = [
            &self.lo * &other.lo,
            &self.lo * &other.hi,
            &self.hi * &other.lo,
            &self.hi * &other.hi,
        ];
        let (lo, hi) = products
            .iter()
            .skip(1)
            .fold((&products[0], &products[0]), |(lo, hi), value| {
                (lo.min(value), hi.max(value))
            });
        Self::enclosing(lo.clone(), hi.clone())
    }

    fn reciprocal(self) -> Option<Self> {
        if self.lo.is_positive() || self.hi.is_negative() {
            Some(Self::enclosing(self.hi.recip(), self.lo.recip()))
        } else {
            None
        }
    }
}

fn bounds(value: &Expr, depth: usize, remaining: &mut usize) -> Option<Bounds> {
    *remaining = remaining.checked_sub(1)?;
    if depth > 16 {
        return None;
    }
    let mut child = |value| bounds(value, depth + 1, remaining);
    match value.view() {
        ExprView::Rational(value) if value.numer().bits() <= 512 && value.denom().bits() <= 512 => {
            Some(Bounds::point(value.clone()))
        }
        ExprView::Add(terms) => {
            let mut sum = Bounds::point(BigRational::zero());
            for term in terms {
                let term = child(term)?;
                sum = Bounds::enclosing(sum.lo + term.lo, sum.hi + term.hi);
            }
            Some(sum)
        }
        ExprView::Mul(factors) => {
            let mut product = Bounds::point(BigRational::one());
            for factor in factors {
                product = product.multiply(child(factor)?);
            }
            Some(product)
        }
        ExprView::Pow { base, exponent } => integer_power_bounds(child(base)?, exponent.to_i32()?),
        ExprView::RationalPow { base, exponent } => {
            rational_power_bounds(child(base)?, exponent, false)
        }
        ExprView::Function { function, args } => match (function.name(), args) {
            ("E", []) => exp_bounds(BigRational::one()),
            ("exp" | "Exp", [argument]) => {
                let argument = child(argument)?;
                Some(Bounds {
                    lo: exp_bounds(argument.lo)?.lo,
                    hi: exp_bounds(argument.hi)?.hi,
                })
            }
            ("log" | "Log" | "ln" | "Ln", [argument]) => {
                let argument = child(argument)?;
                Some(Bounds {
                    lo: log_bounds(argument.lo)?.lo,
                    hi: log_bounds(argument.hi)?.hi,
                })
            }
            ("principal_power", [base, exponent]) => {
                rational_power_bounds(child(base)?, exponent.as_rational()?, true)
            }
            _ => None,
        },
        ExprView::Rational(_) | ExprView::Symbol(_) => None,
    }
}

fn integer_power_bounds(base: Bounds, exponent: i32) -> Option<Bounds> {
    if exponent.unsigned_abs() > 8 {
        return None;
    }
    let mut power = Bounds::point(BigRational::one());
    for _ in 0..exponent.unsigned_abs() {
        power = power.multiply(Bounds {
            lo: base.lo.clone(),
            hi: base.hi.clone(),
        });
    }
    if exponent < 0 {
        power.reciprocal()
    } else {
        Some(power)
    }
}

fn rational_power_bounds(base: Bounds, exponent: &BigRational, principal: bool) -> Option<Bounds> {
    let degree = exponent.denom().to_i32().filter(|n| (1..=4).contains(n))?;
    if degree > 1 && base.lo.is_negative() && (principal || degree % 2 == 0) {
        return None;
    }
    let rooted = Bounds {
        lo: root_bounds(base.lo, degree)?.lo,
        hi: root_bounds(base.hi, degree)?.hi,
    };
    integer_power_bounds(rooted, exponent.numer().to_i32()?)
}

fn root_bounds(value: BigRational, degree: i32) -> Option<Bounds> {
    if degree == 1 || value.is_zero() {
        return Some(Bounds::point(value));
    }
    if value.is_negative() {
        let opposite = root_bounds(-value, degree)?;
        return Some(Bounds {
            lo: -opposite.hi,
            hi: -opposite.lo,
        });
    }
    let two = BigRational::from_integer(2.into());
    let mut lo = BigRational::zero();
    let mut hi = BigRational::one();
    let mut shifts = 0;
    while hi.pow(degree) < value {
        if shifts >= 128 {
            return None;
        }
        lo = hi.clone();
        hi *= &two;
        shifts += 1;
    }
    for _ in 0..96 {
        let mid = (&lo + &hi) / &two;
        match mid.pow(degree).cmp(&value) {
            Ordering::Less => lo = mid,
            Ordering::Equal => return Some(Bounds::point(mid)),
            Ordering::Greater => hi = mid,
        }
    }
    Some(Bounds::enclosing(lo, hi))
}

fn exp_bounds(value: BigRational) -> Option<Bounds> {
    if value.is_negative() {
        return exp_bounds(-value)?.reciprocal();
    }
    if value > BigRational::from_integer(64.into()) {
        return None;
    }
    let mut value = value;
    let mut squarings = 0;
    while value > BigRational::one() {
        value /= BigRational::from_integer(2.into());
        squarings += 1;
    }
    let mut term = BigRational::one();
    let mut sum = term.clone();
    for n in 1..=24 {
        term *= &value / BigRational::from_integer(n.into());
        sum += &term;
    }
    // The omitted positive Taylor tail is at most twice its first term on [0, 1].
    let tail = term * value * BigRational::new(2.into(), 25.into());
    let mut result = Bounds::enclosing(sum.clone(), sum + tail);
    for _ in 0..squarings {
        result = Bounds::enclosing(&result.lo * &result.lo, &result.hi * &result.hi);
    }
    Some(result)
}

fn log_bounds(mut value: BigRational) -> Option<Bounds> {
    if !value.is_positive() {
        return None;
    }
    if value < BigRational::one() {
        let inverse = log_bounds(value.recip())?;
        return Some(Bounds {
            lo: -inverse.hi,
            hi: -inverse.lo,
        });
    }
    let two = BigRational::from_integer(2.into());
    let mut shift = 0;
    while value > two {
        if shift == 64 {
            return None;
        }
        value /= &two;
        shift += 1;
    }
    let main = log_unit_bounds(value);
    if shift == 0 {
        return Some(main);
    }
    let shift = BigRational::from_integer(shift.into());
    let log_two = log_unit_bounds(two);
    Some(Bounds::enclosing(
        main.lo + &shift * log_two.lo,
        main.hi + shift * log_two.hi,
    ))
}

fn log_unit_bounds(value: BigRational) -> Bounds {
    let one = BigRational::one();
    let two = BigRational::from_integer(2.into());
    let ratio = (&value - &one) / (value + &one);
    let squared = &ratio * &ratio;
    let mut term = ratio;
    let mut sum = BigRational::zero();
    for n in 0..24 {
        sum += &term / BigRational::from_integer((2 * n + 1).into());
        term *= &squared;
    }
    // log(u) = 2 atanh((u - 1)/(u + 1)); bound the omitted tail geometrically.
    let tail = term / (one - squared) / BigRational::from_integer(49.into());
    Bounds::enclosing(&two * &sum, two * (sum + tail))
}
