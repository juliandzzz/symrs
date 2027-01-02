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
mod tests {
    use super::*;

    use crate::DomainCondition;
    use crate::math::REAL_POSITIVE_DOMAIN_PREDICATE;

    fn integer(value: i64) -> Expr {
        Expr::integer(value)
    }

    fn rational(numerator: i64, denominator: i64) -> Expr {
        Expr::rational(numerator, denominator).expect("nonzero denominator")
    }

    #[test]
    fn exact_integer_rational_and_fraction_membership_is_tristate() {
        assert_eq!(is_exact_integer(&integer(-7)), PredicateDecision::True);
        assert_eq!(is_exact_integer(&rational(6, 2)), PredicateDecision::True);
        assert_eq!(is_exact_integer(&rational(1, 2)), PredicateDecision::False);
        assert_eq!(is_exact_rational(&rational(-5, 3)), PredicateDecision::True);
        assert_eq!(is_exact_fraction(&rational(-5, 3)), PredicateDecision::True);
        assert_eq!(is_exact_fraction(&integer(4)), PredicateDecision::False);
        let x = Expr::symbol("x");
        assert_eq!(is_exact_integer(&x), PredicateDecision::Unknown);
        assert_eq!(is_exact_rational(&x), PredicateDecision::Unknown);
        assert_eq!(is_exact_fraction(&x), PredicateDecision::Unknown);
    }

    #[test]
    fn rational_function_normalization_decides_symbolic_identities_only() {
        let x = Expr::symbol("x");
        let x_inverse = Expr::pow(x.clone(), -1).expect("x is not known zero");
        let canceled = Expr::mul([x.clone(), x_inverse]);
        assert_eq!(is_exact_integer(&canceled), PredicateDecision::True);
        let x_plus_one = Expr::add([x.clone(), integer(1)]);
        let x_plus_two = Expr::add([x.clone(), integer(2)]);
        assert_eq!(
            exact_greater_than(&x_plus_two, &x_plus_one),
            PredicateDecision::True
        );
        assert_eq!(
            exact_equal(&x_plus_two, &x_plus_one),
            PredicateDecision::False
        );
        let square = Expr::pow(x.clone(), 2).expect("square");
        assert_eq!(
            exact_equal(&square, &integer(0)),
            PredicateDecision::Unknown
        );
        assert_eq!(
            exact_greater_than(&x, &integer(0)),
            PredicateDecision::Unknown
        );
    }

    #[test]
    fn exact_equality_proves_safe_algebraic_and_elementary_identities() {
        let x = Expr::symbol("x");
        let x_plus_one = Expr::add([x.clone(), integer(1)]);
        let expanded = Expr::add([Expr::mul([integer(2), x.clone()]), integer(2)]);
        let factored = Expr::mul([integer(2), x_plus_one.clone()]);
        assert_eq!(exact_equal(&expanded, &factored), PredicateDecision::True);
        assert_eq!(
            exact_not_equal(&expanded, &factored),
            PredicateDecision::False
        );
        assert_eq!(
            exact_equal(&x_plus_one, &Expr::add([x.clone(), integer(2)])),
            PredicateDecision::False
        );

        let sine = Expr::apply("sin", [x.clone()]);
        let cosine = Expr::apply("cos", [x]);
        let pythagorean = Expr::add([
            Expr::pow(sine, 2).expect("sine square"),
            Expr::pow(cosine, 2).expect("cosine square"),
        ]);
        assert_eq!(
            exact_equal(&pythagorean, &integer(1)),
            PredicateDecision::True
        );
    }

    #[test]
    fn exact_gaussian_rational_equalities_are_decided_conservatively() {
        let imaginary = Expr::exact_constant(crate::ExactConstant::ImaginaryUnit);
        let zero = integer(0);
        let one = integer(1);
        let negative_imaginary = Expr::mul([integer(-1), imaginary.clone()]);

        assert_eq!(exact_equal(&imaginary, &zero), PredicateDecision::False);
        assert_eq!(exact_not_equal(&imaginary, &zero), PredicateDecision::True);
        assert_eq!(
            exact_equal(&imaginary, &negative_imaginary),
            PredicateDecision::False
        );
        assert_eq!(
            exact_not_equal(&imaginary, &negative_imaginary),
            PredicateDecision::True
        );

        let one_plus_i = Expr::add([one.clone(), imaginary.clone()]);
        let one_minus_i = Expr::add([one, negative_imaginary]);
        assert_eq!(
            exact_equal(&one_plus_i, &one_minus_i),
            PredicateDecision::False
        );
        assert_eq!(
            exact_not_equal(&one_plus_i, &one_minus_i),
            PredicateDecision::True
        );

        let square = Expr::pow(
            Expr::add([integer(2), Expr::mul([integer(3), imaginary.clone()])]),
            2,
        )
        .expect("positive integer power");
        let expected = Expr::add([integer(-5), Expr::mul([integer(12), imaginary.clone()])]);
        assert_eq!(exact_equal(&square, &expected), PredicateDecision::True);
        assert_eq!(
            exact_equal(
                &Expr::pow(imaginary.clone(), 2).expect("imaginary square"),
                &integer(-1),
            ),
            PredicateDecision::True
        );

        let symbolic = Expr::add([Expr::symbol("x"), imaginary]);
        assert_eq!(exact_equal(&symbolic, &zero), PredicateDecision::Unknown);
        assert_eq!(
            exact_not_equal(&symbolic, &zero),
            PredicateDecision::Unknown
        );
    }

    #[test]
    fn rational_cancellation_keeps_removable_holes_unknown() {
        let x = Expr::symbol("x");
        let denominator = Expr::add([x.clone(), integer(-1)]);
        let numerator = Expr::add([Expr::pow(x.clone(), 2).expect("square"), integer(-1)]);
        let quotient = Expr::mul([
            numerator,
            Expr::pow(denominator, -1).expect("symbolic denominator"),
        ]);
        let expected = Expr::add([x, integer(1)]);

        assert!(
            quotient
                .domain_conditions()
                .iter()
                .any(|condition| matches!(condition, DomainCondition::NonZero(_)))
        );
        assert_eq!(
            exact_equal(&quotient, &expected),
            PredicateDecision::Unknown
        );
        assert_eq!(
            exact_not_equal(&quotient, &expected),
            PredicateDecision::Unknown
        );
    }

    #[test]
    fn exp_log_equality_requires_its_positive_domain_condition() {
        let x = Expr::symbol("x");
        let exp_log = Expr::apply("exp", [Expr::apply("log", [x.clone()])]);
        assert_eq!(exact_equal(&exp_log, &x), PredicateDecision::Unknown);

        let positive_x = x.with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [Expr::symbol("x")],
        ));
        assert_eq!(exact_equal(&exp_log, &positive_x), PredicateDecision::True);
    }

    #[test]
    fn nonzero_symbolic_polynomial_difference_remains_unknown() {
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let c = Expr::symbol("c");
        let d = Expr::symbol("d");
        let m = Expr::symbol("m");
        let determinant = Expr::add([
            Expr::mul([a, d]),
            Expr::mul([integer(-1), b, c, Expr::add([m, integer(2)])]),
        ]);
        assert_eq!(
            exact_equal(&determinant, &integer(0)),
            PredicateDecision::Unknown
        );
        assert_eq!(
            exact_not_equal(&determinant, &integer(0)),
            PredicateDecision::Unknown
        );
    }

    #[test]
    fn exact_signs_cover_exponentials_squares_and_hyperbolic_identities() {
        let x = Expr::symbol("x");
        let exponential = Expr::apply("exp", [x.clone()]);
        assert_eq!(is_exact_positive(&exponential), PredicateDecision::True);
        assert_eq!(
            is_exact_negative(&Expr::apply("cosh", [x.clone()])),
            PredicateDecision::False
        );

        let square = Expr::pow(x.clone(), 2).expect("square");
        assert_eq!(
            exact_greater_or_equal(&square, &integer(0)),
            PredicateDecision::True
        );
        assert_eq!(
            exact_less_than(&square, &integer(0)),
            PredicateDecision::False
        );
        assert_eq!(
            exact_greater_than(&square, &integer(0)),
            PredicateDecision::Unknown
        );

        let hyperbolic_identity = Expr::add([
            Expr::pow(Expr::apply("cosh", [x.clone()]), 2).expect("cosh square"),
            Expr::mul([
                integer(-1),
                Expr::pow(Expr::apply("sinh", [x]), 2).expect("sinh square"),
            ]),
        ]);
        assert_eq!(
            exact_equal(&hyperbolic_identity, &integer(1)),
            PredicateDecision::True
        );
    }

    #[test]
    fn supported_domain_guards_answer_sign_and_nonzero_queries() {
        let x = Expr::symbol("x");
        let positive = x.with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [x.clone()],
        ));
        assert_eq!(is_exact_positive(&positive), PredicateDecision::True);
        assert_eq!(
            exact_greater_than(&positive, &integer(0)),
            PredicateDecision::True
        );
        assert_eq!(
            exact_less_or_equal(&positive, &integer(0)),
            PredicateDecision::False
        );
        assert_eq!(is_exact_integer(&positive), PredicateDecision::Unknown);
        let nonzero = x.with_domain_condition(DomainCondition::NonZero(x.clone()));
        assert_eq!(exact_equal(&nonzero, &integer(0)), PredicateDecision::False);
        assert_eq!(
            exact_not_equal(&nonzero, &integer(0)),
            PredicateDecision::True
        );
    }

    #[test]
    fn unsupported_symbolic_expressions_remain_unknown_not_false() {
        let x = Expr::symbol("x");
        let sine = Expr::apply("Sin", [x.clone()]);
        assert_eq!(is_exact_rational(&sine), PredicateDecision::Unknown);
        assert_eq!(is_exact_integer(&sine), PredicateDecision::Unknown);
        assert_eq!(
            exact_greater_than(&sine, &integer(0)),
            PredicateDecision::Unknown
        );
        let huge_power = Expr::pow(Expr::symbol("x"), 1_000_000).expect("positive integer power");
        assert_eq!(is_exact_rational(&huge_power), PredicateDecision::Unknown);
    }

    #[test]
    fn direct_all_predicates_have_logical_empty_conjunctions() {
        assert_eq!(all_exact_integers(&[]), PredicateDecision::True);
        assert_eq!(all_exact_rationals(&[]), PredicateDecision::True);
        assert_eq!(all_exact_fractions(&[]), PredicateDecision::True);
    }
}
