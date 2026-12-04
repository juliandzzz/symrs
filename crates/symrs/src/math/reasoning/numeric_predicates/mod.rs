//! Exact, conservative numeric predicates over rational and elementary forms.
//!
//! Numeric values are decided in Q using the existing rational-function
//! normalizer. Equality also uses bounded elementary normalization when domain
//! conditions are unchanged. An unresolved symbolic value is Unknown, not
//! False. Exact expression conversion uses conservative size estimates.

use num_traits::{One, Zero};

use crate::Expr;
use crate::math::elementary_simplification::simplify_rational_then_elementary;
use crate::math::rational_function::RationalFunction;

mod comparison;
mod estimate;
mod sign;
mod value;

use comparison::{
    compare, decision_for_rational_comparison, has_rational_hole,
    operand_domain_conditions_are_preserved, ordering_from_signs, same_domain_conditions,
};
use estimate::estimate_difference;
use sign::{
    NEGATIVE_SIGN, POSITIVE_SIGN, contains_imaginary_unit, explicitly_nonzero, is_exact_zero,
    known_sign,
};
use value::{exact_gaussian_rational_value, exact_rational_value};

pub(crate) use sign::{
    exact_sign_mask, integer_power_sign_mask, is_real_expression, multiply_sign_masks,
    rational_power_sign_mask, sum_sign_masks,
};

const MAX_EXPRESSION_NODES: usize = 2_048;
const MAX_EXPRESSION_DEPTH: usize = 256;
const MAX_POLYNOMIAL_TERMS: usize = 4_096;
const MAX_TOTAL_DEGREE: usize = 256;
const MAX_INTEGER_POWER: usize = 128;
const MAX_COEFFICIENT_BITS: u64 = 16_384;

#[derive(Clone, Copy)]
pub(super) enum Relation {
    Greater,
    Less,
    GreaterOrEqual,
    LessOrEqual,
}

/// A three-valued answer to an exact mathematical predicate.
///
/// Unknown means neither truth value was established by the supported exact
/// rational-expression and guard reasoning. In particular, it is not an alias
/// for False.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PredicateDecision {
    /// The predicate follows exactly from the supported input semantics.
    True,
    /// The negation follows exactly from the supported input semantics.
    False,
    /// Available exact procedures could not decide the predicate.
    Unknown,
}

impl PredicateDecision {
    /// Returns the exact three-valued negation.
    pub const fn negate(self) -> Self {
        match self {
            Self::True => Self::False,
            Self::False => Self::True,
            Self::Unknown => Self::Unknown,
        }
    }

    /// Returns strong-Kleene conjunction.
    pub const fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::False, _) | (_, Self::False) => Self::False,
            (Self::True, Self::True) => Self::True,
            _ => Self::Unknown,
        }
    }

    /// Returns strong-Kleene disjunction.
    pub const fn or(self, other: Self) -> Self {
        match (self, other) {
            (Self::True, _) | (_, Self::True) => Self::True,
            (Self::False, Self::False) => Self::False,
            _ => Self::Unknown,
        }
    }
}

/// Tests whether an expression is provably an explicit exact integer.
///
/// This includes rational expressions that the exact rational-function
/// normalizer reduces to an integer constant. A free symbol, a nonconstant
/// rational function, an unsupported function, or an over-budget expression
/// yields Unknown.
pub fn is_exact_integer(value: &Expr) -> PredicateDecision {
    match exact_rational_value(value) {
        Some(value) if value.denom().is_one() => PredicateDecision::True,
        Some(_) => PredicateDecision::False,
        None => PredicateDecision::Unknown,
    }
}

/// Tests whether an expression is provably an explicit exact rational number.
///
/// Integers are rational. Symbolic values are Unknown unless supported exact
/// normalization reduces them to a rational constant.
pub fn is_exact_rational(value: &Expr) -> PredicateDecision {
    if exact_rational_value(value).is_some() {
        PredicateDecision::True
    } else {
        PredicateDecision::Unknown
    }
}

/// Tests whether an expression is provably a noninteger rational number.
pub fn is_exact_fraction(value: &Expr) -> PredicateDecision {
    match exact_rational_value(value) {
        Some(value) if value.denom().is_one() => PredicateDecision::False,
        Some(_) => PredicateDecision::True,
        None => PredicateDecision::Unknown,
    }
}

/// Tests whether all values are exact integers; the empty conjunction is True.
pub fn all_exact_integers(values: &[Expr]) -> PredicateDecision {
    values
        .iter()
        .fold(PredicateDecision::True, |result, value| {
            result.and(is_exact_integer(value))
        })
}

/// Tests whether all values are exact rationals; the empty conjunction is True.
pub fn all_exact_rationals(values: &[Expr]) -> PredicateDecision {
    values
        .iter()
        .fold(PredicateDecision::True, |result, value| {
            result.and(is_exact_rational(value))
        })
}

/// Tests whether all values are noninteger rationals; the empty conjunction is True.
pub fn all_exact_fractions(values: &[Expr]) -> PredicateDecision {
    values
        .iter()
        .fold(PredicateDecision::True, |result, value| {
            result.and(is_exact_fraction(value))
        })
}

/// Tests exact equality of two supported expressions.
///
/// Rational-function identities and supported elementary identities can prove
/// equality when they preserve the operands' definedness. A removable rational
/// hole is deliberately not erased into an unconditional equality: if either
/// operand carries a nonzero restriction from a denominator, the result stays
/// Unknown. A nonzero rational-function difference proves inequality only when
/// it is a nonzero rational constant and both operands have no domain guards;
/// nonconstant differences may vanish at particular symbolic values. Bounded
/// exact arithmetic also decides expressions in the Gaussian rationals Q(i).
pub fn exact_equal(left: &Expr, right: &Expr) -> PredicateDecision {
    if left == right {
        return PredicateDecision::True;
    }

    if let (Some(left_value), Some(right_value)) = (left.as_rational(), right.as_rational()) {
        return decision_for_rational_comparison(left_value.cmp(right_value));
    }

    if (contains_imaginary_unit(left) || contains_imaginary_unit(right))
        && let (Some(left_value), Some(right_value)) = (
            exact_gaussian_rational_value(left),
            exact_gaussian_rational_value(right),
        )
    {
        return if left_value == right_value {
            PredicateDecision::True
        } else {
            PredicateDecision::False
        };
    }

    if let (Some(left_value), Some(right_value)) =
        (exact_rational_value(left), exact_rational_value(right))
        && !has_rational_hole(left)
        && !has_rational_hole(right)
    {
        return decision_for_rational_comparison(left_value.cmp(&right_value));
    }

    let difference = Expr::add([left.clone(), Expr::mul([Expr::integer(-1), right.clone()])]);
    if estimate_difference(left, right).is_some()
        && let Ok(normalized) = RationalFunction::from_expr_algebraic(&difference)
    {
        if normalized.is_zero() {
            if has_rational_hole(left)
                || has_rational_hole(right)
                || !operand_domain_conditions_are_preserved(left, right, &difference)
            {
                return PredicateDecision::Unknown;
            }
            return PredicateDecision::True;
        }
        if normalized
            .as_rational()
            .is_some_and(|value| !value.is_zero())
            && left.domain_conditions().is_empty()
            && right.domain_conditions().is_empty()
        {
            return PredicateDecision::False;
        }
    }

    if let Ok(simplified) = simplify_rational_then_elementary(&difference)
        && simplified.as_rational().is_some_and(Zero::is_zero)
        && !has_rational_hole(left)
        && !has_rational_hole(right)
        && operand_domain_conditions_are_preserved(left, right, &difference)
        && same_domain_conditions(&difference, &simplified)
    {
        return PredicateDecision::True;
    }

    if explicitly_nonzero(left) && is_exact_zero(right)
        || explicitly_nonzero(right) && is_exact_zero(left)
        || ordering_from_signs(known_sign(left), known_sign(right)).is_some()
    {
        PredicateDecision::False
    } else {
        PredicateDecision::Unknown
    }
}

/// Tests exact inequality of two supported expressions.
pub fn exact_not_equal(left: &Expr, right: &Expr) -> PredicateDecision {
    exact_equal(left, right).negate()
}

/// Tests whether a supported exact rational expression is strictly greater.
pub fn exact_greater_than(left: &Expr, right: &Expr) -> PredicateDecision {
    compare(left, right, Relation::Greater)
}

/// Tests whether a supported exact rational expression is strictly less.
pub fn exact_less_than(left: &Expr, right: &Expr) -> PredicateDecision {
    compare(left, right, Relation::Less)
}

/// Tests whether a supported exact rational expression is greater or equal.
pub fn exact_greater_or_equal(left: &Expr, right: &Expr) -> PredicateDecision {
    compare(left, right, Relation::GreaterOrEqual)
}

/// Tests whether a supported exact rational expression is less or equal.
pub fn exact_less_or_equal(left: &Expr, right: &Expr) -> PredicateDecision {
    compare(left, right, Relation::LessOrEqual)
}

/// Tests an exact integer-greater-than predicate: IntegerQ(value) && value > bound.
pub fn exact_integer_greater_than(value: &Expr, bound: &Expr) -> PredicateDecision {
    is_exact_integer(value).and(exact_greater_than(value, bound))
}

/// Tests an exact integer-less-than predicate: IntegerQ(value) && value < bound.
pub fn exact_integer_less_than(value: &Expr, bound: &Expr) -> PredicateDecision {
    is_exact_integer(value).and(exact_less_than(value, bound))
}

/// Tests an exact integer-greater-or-equal predicate.
pub fn exact_integer_greater_or_equal(value: &Expr, bound: &Expr) -> PredicateDecision {
    is_exact_integer(value).and(exact_greater_or_equal(value, bound))
}

/// Tests an exact integer-less-or-equal predicate.
pub fn exact_integer_less_or_equal(value: &Expr, bound: &Expr) -> PredicateDecision {
    is_exact_integer(value).and(exact_less_or_equal(value, bound))
}

/// Tests whether an exact value is provably positive, including explicit guards.
pub fn is_exact_positive(value: &Expr) -> PredicateDecision {
    let signs = exact_sign_mask(value);
    if signs == 0 {
        PredicateDecision::Unknown
    } else if signs & !POSITIVE_SIGN == 0 {
        PredicateDecision::True
    } else if signs & POSITIVE_SIGN == 0 {
        PredicateDecision::False
    } else {
        PredicateDecision::Unknown
    }
}

/// Tests whether an exact value is provably negative.
pub fn is_exact_negative(value: &Expr) -> PredicateDecision {
    let signs = exact_sign_mask(value);
    if signs == 0 {
        PredicateDecision::Unknown
    } else if signs & !NEGATIVE_SIGN == 0 {
        PredicateDecision::True
    } else if signs & NEGATIVE_SIGN == 0 {
        PredicateDecision::False
    } else {
        PredicateDecision::Unknown
    }
}

#[cfg(test)]
mod tests;
