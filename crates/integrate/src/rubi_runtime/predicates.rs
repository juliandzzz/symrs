//! Exact scalar, structural, and ordering predicates for compiled RUBI rules.

use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::{
    Assumptions, Predicate, PredicateDecision, exact_equal, exact_greater_or_equal,
    exact_greater_than, is_exact_fraction, is_exact_integer, is_exact_rational,
    simplify_elementary,
};
use symrs::simplification::{SimplifyGoal, SimplifyLimits, simplify};
use symrs::{TransformLimits, rational_cancellation_with_limits, simplify_full};
use symrs_core::{Expr, ExprView, Symbol};

use crate::rule::algebraic;

pub fn free_q(expr: &Expr, vars: &Expr) -> bool {
    // In rule guards a List of variables stands for alternatives, not one pattern.
    if let Some(vars) = call_args(vars, "List") {
        return vars.iter().all(|var| free_q(expr, var));
    }
    if let Some(symbol) = vars.as_symbol() {
        return free_of_symbol(expr, symbol);
    }
    !any_value(expr, |node| {
        same_value(node, vars) || power_exponent_matches(node, vars)
    })
}

pub(super) fn free_of_symbol(expr: &Expr, x: &Symbol) -> bool {
    !any_value(expr, |node| {
        node.as_symbol() == Some(x) || head_name(node) == Some(x.name())
    })
}

pub fn eq_q(a: &Expr, b: &Expr) -> bool {
    if same_value(a, b) {
        return true;
    }
    match exact_equal(a, b) {
        PredicateDecision::True => return true,
        PredicateDecision::False => return false,
        PredicateDecision::Unknown => {}
    }
    let difference = difference(a, b);
    if let Some(order) = quadratic_order(a, b).or_else(|| quadratic_sign(&difference)) {
        return order.is_eq();
    }
    let difference = normalize(&difference);
    is_zero(&difference)
        || rational_cancellation_with_limits(&difference, TransformLimits::default())
            .is_ok_and(|result| is_zero(result.target()))
}

// RUBI treats failure to establish equality as NeQ, not as a proof of inequality.
pub fn ne_q(a: &Expr, b: &Expr) -> bool {
    !eq_q(a, b)
}

pub fn integer_q(expr: &Expr) -> bool {
    number_q(expr, is_exact_integer)
}

pub fn integers_q(exprs: &[Expr]) -> bool {
    !exprs.is_empty() && exprs.iter().all(integer_q)
}

pub fn rational_q(expr: &Expr) -> bool {
    number_q(expr, is_exact_rational)
}

pub fn fraction_q(expr: &Expr) -> bool {
    number_q(expr, is_exact_fraction)
}

pub fn half_integer_q(expr: &Expr) -> bool {
    rational_value(expr).is_some_and(|value| *value.denom() == 2.into())
}

pub fn igt_q(a: &Expr, b: &Expr) -> bool {
    integer_q(a) && gt_q(a, b)
}

pub fn ilt_q(a: &Expr, b: &Expr) -> bool {
    integer_q(a) && lt_q(a, b)
}

pub fn ige_q(a: &Expr, b: &Expr) -> bool {
    integer_q(a) && ge_q(a, b)
}

pub fn ile_q(a: &Expr, b: &Expr) -> bool {
    integer_q(a) && le_q(a, b)
}

pub fn gt_q(a: &Expr, b: &Expr) -> bool {
    ordered(a, b, true)
}

pub fn lt_q(a: &Expr, b: &Expr) -> bool {
    gt_q(b, a)
}

pub fn ge_q(a: &Expr, b: &Expr) -> bool {
    ordered(a, b, false)
}

pub fn le_q(a: &Expr, b: &Expr) -> bool {
    ge_q(b, a)
}

pub fn pos_q(expr: &Expr) -> bool {
    gt_q(expr, &Expr::integer(0))
}

pub fn neg_q(expr: &Expr) -> bool {
    lt_q(expr, &Expr::integer(0))
}

pub fn non_pos_q(expr: &Expr) -> bool {
    le_q(expr, &Expr::integer(0))
}

pub fn non_neg_q(expr: &Expr) -> bool {
    ge_q(expr, &Expr::integer(0))
}

pub fn false_q(expr: &Expr) -> bool {
    boolean_literal(expr) == Some(false)
}

pub fn not_q(expr: &Expr) -> bool {
    boolean_value(expr) == Some(false)
}

pub fn sum_q(expr: &Expr) -> bool {
    matches!(expr.view(), ExprView::Add(_))
}

pub fn nonsum_q(expr: &Expr) -> bool {
    !sum_q(expr)
}

pub fn product_q(expr: &Expr) -> bool {
    matches!(expr.view(), ExprView::Mul(_))
}

pub fn power_q(expr: &Expr) -> bool {
    matches!(
        expr.view(),
        ExprView::Pow { .. } | ExprView::RationalPow { .. }
    ) || matches!(expr.view(), ExprView::Function { function, args: [_, _] }
            if matches!(function.name(), "Power" | "real_power"))
}

pub fn sum_simpler_q(a: &Expr, b: &Expr) -> bool {
    let a = normalize(a);
    let b = normalize(b);
    if let (Some(a), Some(b)) = (a.as_rational(), b.as_rational()) {
        return if b.is_positive() {
            a < &BigRational::from_integer((-1).into())
        } else {
            !b.is_zero() && *a >= -b
        };
    }
    let a = expanded(&a);
    let b = expanded(&b);
    if is_zero(&b) {
        return false;
    }
    terms(&b).iter().all(|term| {
        (sum_q(&b) && term.as_rational().is_some())
            || terms(&a)
                .iter()
                .any(|existing| simplifies_term(existing, term))
    })
}

pub fn simpler_q(a: &Expr, b: &Expr) -> bool {
    simpler_order(a, b).is_lt()
}

pub fn simpler_sqrt_q(a: &Expr, b: &Expr) -> bool {
    let a = normalize(a);
    let b = normalize(b);
    match (neg_q(&a), neg_q(&b)) {
        (false, true) => return true,
        (true, false) => return false,
        _ => {}
    }
    let root_a = principal_sqrt(&a).unwrap_or_else(|| Expr::apply("Sqrt", [a.clone()]));
    let root_b = principal_sqrt(&b).unwrap_or_else(|| Expr::apply("Sqrt", [b.clone()]));
    match (root_a.as_rational(), root_b.as_rational()) {
        (Some(a), Some(b)) => {
            return b
                .is_integer()
                .cmp(&a.is_integer())
                .then_with(|| a.cmp(b))
                .is_lt();
        }
        (Some(_), None) => return true,
        (None, Some(_)) => return false,
        (None, None) => {}
    }
    let positive_a = pos_q(&a);
    let positive_b = pos_q(&b);
    positive_b
        .cmp(&positive_a)
        .then_with(|| leaf_count(&root_a).cmp(&leaf_count(&root_b)))
        .then_with(|| {
            if positive_a || same_value(&a, &b) {
                Ordering::Equal
            } else {
                a.cmp(&b)
            }
        })
        .is_lt()
}

pub fn inverse_function_free_q(expr: &Expr, x: &Symbol) -> bool {
    let mut pending = vec![expr];
    while let Some(node) = pending.pop() {
        if let ExprView::Function { function, args } = node.view()
            && inverse_head(function.name(), args.len())
        {
            if !free_of_symbol(node, x) {
                return false;
            }
        } else {
            pending.extend(node.children());
        }
    }
    true
}

pub fn int_part(expr: &Expr, scale: Option<&Expr>) -> Expr {
    part(expr, scale, Part::Integer)
}

pub fn frac_part(expr: &Expr, scale: Option<&Expr>) -> Expr {
    part(expr, scale, Part::Fractional)
}

pub fn nice_sqrt_q(expr: &Expr) -> bool {
    let expr = normalize(expr);
    if let Some(value) = expr.as_rational() {
        return value.is_positive();
    }
    principal_sqrt(&expr).is_some_and(|root| !fractional_power_factor(&root))
}

pub fn perfect_square_q(expr: &Expr) -> bool {
    perfect_square_base(&normalize(expr)).is_some()
}

pub(super) fn normalize(expr: &Expr) -> Expr {
    if matches!(expr.view(), ExprView::Rational(_) | ExprView::Symbol(_)) {
        return expr.clone();
    }
    let elementary = simplify_elementary(expr).ok().filter(|candidate| {
        candidate.domain_conditions().iter().all(|condition| {
            expr.domain_conditions().contains(condition)
                || Assumptions::new().decide_domain_condition(condition) == PredicateDecision::True
        })
    });
    simplify_full(elementary.as_ref().unwrap_or(expr), None)
}

fn any_value(expr: &Expr, mut test: impl FnMut(&Expr) -> bool) -> bool {
    let mut pending = vec![expr];
    while let Some(node) = pending.pop() {
        if test(node) {
            return true;
        }
        pending.extend(node.children());
    }
    false
}

fn call_args<'a>(expr: &'a Expr, head: &str) -> Option<&'a [Expr]> {
    match expr.view() {
        ExprView::Function { function, args } if function.name() == head => Some(args),
        _ => None,
    }
}

fn head_name(expr: &Expr) -> Option<&str> {
    match expr.view() {
        ExprView::Add(_) => Some("Plus"),
        ExprView::Mul(_) => Some("Times"),
        ExprView::Pow { .. } | ExprView::RationalPow { .. } => Some("Power"),
        ExprView::Function { function, .. } => Some(function.name()),
        ExprView::Symbol(_) | ExprView::Rational(_) => None,
    }
}

fn same_value(a: &Expr, b: &Expr) -> bool {
    a == b
        || ((!a.domain_conditions().is_empty() || !b.domain_conditions().is_empty())
            && matches!((algebraic(a), algebraic(b)), (Ok(a), Ok(b)) if a == b))
}

fn same_values(a: &[Expr], b: &[Expr]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_value(a, b))
}

fn power_exponent_matches(expr: &Expr, needle: &Expr) -> bool {
    let Some(needle) = needle.as_rational() else {
        return false;
    };
    match expr.view() {
        ExprView::Pow { exponent, .. } => needle.is_integer() && exponent == needle.numer(),
        ExprView::RationalPow { exponent, .. } => exponent == needle,
        _ => false,
    }
}

fn difference(a: &Expr, b: &Expr) -> Expr {
    Expr::add(std::iter::once(a.clone()).chain(terms(b).iter().map(negated)))
        .with_conditions(b.domain_conditions().iter().cloned())
}

fn negated(expr: &Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expr.clone()])
}

fn is_zero(expr: &Expr) -> bool {
    expr.as_rational().is_some_and(Zero::is_zero)
}

fn number_q(expr: &Expr, test: fn(&Expr) -> PredicateDecision) -> bool {
    match test(expr) {
        PredicateDecision::True => true,
        PredicateDecision::False => false,
        PredicateDecision::Unknown => test(&normalize(expr)) == PredicateDecision::True,
    }
}

fn rational_value(expr: &Expr) -> Option<BigRational> {
    let expr = normalize(expr);
    if let Some(value) = expr.as_rational() {
        return Some(value.clone());
    }
    rational_cancellation_with_limits(&expr, TransformLimits::default())
        .ok()?
        .target()
        .as_rational()
        .cloned()
}

fn ordered(a: &Expr, b: &Expr, strict: bool) -> bool {
    try_ordered(a, b, strict).unwrap_or(false)
}

pub(super) fn try_ordered(a: &Expr, b: &Expr, strict: bool) -> Option<bool> {
    let imaginary = Symbol::new("I");
    if !free_of_symbol(a, &imaginary) || !free_of_symbol(b, &imaginary) {
        return None;
    }
    let exact = if strict {
        exact_greater_than(a, b)
    } else {
        exact_greater_or_equal(a, b)
    };
    match exact {
        PredicateDecision::True => return Some(true),
        PredicateDecision::False => return Some(false),
        PredicateDecision::Unknown => {}
    }
    let difference = difference(a, b);
    if let Some(order) = quadratic_order(a, b)
        .or_else(|| quadratic_sign(&difference))
        .or_else(|| radical_sum_sign(&difference))
    {
        return Some(order.is_gt() || (!strict && order.is_eq()));
    }
    let difference = normalize(&difference);
    let predicate = if strict {
        Predicate::positive(difference)
    } else {
        Predicate::nonnegative(difference)
    };
    match Assumptions::new().decide(&predicate) {
        PredicateDecision::True => Some(true),
        PredicateDecision::False => Some(false),
        PredicateDecision::Unknown => None,
    }
}

fn quadratic_sign(expr: &Expr) -> Option<Ordering> {
    if let ExprView::Add([a, b]) = expr.view() {
        return quadratic_order(a, &negated(b));
    }
    squared_magnitude(expr).map(|(sign, _)| sign)
}

fn quadratic_order(a: &Expr, b: &Expr) -> Option<Ordering> {
    let (a_sign, a_square) = squared_magnitude(a)?;
    let (b_sign, b_square) = squared_magnitude(b)?;
    Some(a_sign.cmp(&b_sign).then_with(|| {
        if a_sign.is_lt() {
            b_square.cmp(&a_square)
        } else {
            a_square.cmp(&b_square)
        }
    }))
}

fn squared_magnitude(expr: &Expr) -> Option<(Ordering, BigRational)> {
    let (coefficient, factors) = split_coefficient(expr);
    if !bounded_coefficient(&coefficient) {
        return None;
    }
    let square = &coefficient * &coefficient;
    let sign = coefficient.cmp(&BigRational::zero());
    let radicand = match factors {
        [] => return Some((sign, square)),
        [factor] => match factor.view() {
            ExprView::RationalPow { base, exponent } if *exponent == half() => base,
            ExprView::Function {
                function,
                args: [base],
            } if matches!(function.name(), "Sqrt" | "sqrt") => base,
            _ => return None,
        },
        _ => return None,
    };
    let radicand = radicand.as_rational()?;
    if radicand.is_negative() || !bounded_coefficient(radicand) {
        return None;
    }
    let square = square * radicand;
    Some((
        if square.is_zero() {
            Ordering::Equal
        } else {
            sign
        },
        square,
    ))
}

fn bounded_coefficient(value: &BigRational) -> bool {
    const MAX_BITS: u64 = 4096;
    value.numer().bits().saturating_add(value.denom().bits()) <= MAX_BITS
}

fn radical_sum_sign(expr: &Expr) -> Option<Ordering> {
    const MAX_TERMS: usize = 32;
    let ExprView::Add(terms) = expr.view() else {
        return None;
    };
    if terms.len() > MAX_TERMS {
        return None;
    }
    let magnitudes = terms
        .iter()
        .map(squared_magnitude)
        .collect::<Option<Vec<_>>>()?;
    for bits in [8, 16, 32, 64, 128] {
        let mut lower = BigRational::zero();
        let mut upper = BigRational::zero();
        for (sign, square) in &magnitudes {
            let (lo, hi) = dyadic_root_bounds(square, bits);
            if sign.is_lt() {
                lower -= hi;
                upper -= lo;
            } else {
                lower += lo;
                upper += hi;
            }
        }
        if lower.is_positive() {
            return Some(Ordering::Greater);
        }
        if upper.is_negative() {
            return Some(Ordering::Less);
        }
        if lower.is_zero() && upper.is_zero() {
            return Some(Ordering::Equal);
        }
    }
    None
}

fn dyadic_root_bounds(square: &BigRational, bits: usize) -> (BigRational, BigRational) {
    // The integer square root of the scaled quotient is floor(2^bits * sqrt(square)).
    let scale = BigRational::one().denom().clone() << bits;
    let n = ((square.numer() << (2 * bits)) / square.denom()).sqrt();
    let lower = BigRational::new(n.clone(), scale.clone());
    let upper = if &lower * &lower == *square {
        lower.clone()
    } else {
        BigRational::new(n + 1u8, scale)
    };
    (lower, upper)
}

fn boolean_literal(expr: &Expr) -> Option<bool> {
    let name = match expr.view() {
        ExprView::Symbol(symbol) => symbol.name(),
        ExprView::Function { function, args: [] } => function.name(),
        _ => return None,
    };
    match name {
        "False" => Some(false),
        "True" => Some(true),
        _ => None,
    }
}

fn boolean_value(expr: &Expr) -> Option<bool> {
    match call_args(expr, "Not") {
        Some([value]) => boolean_value(value).map(|value| !value),
        _ => boolean_literal(expr),
    }
}

fn expanded(expr: &Expr) -> Expr {
    simplify(expr, &[], SimplifyGoal::Expand, SimplifyLimits::default())
        .map_or_else(|_| expr.clone(), |value| value.target().clone())
}

fn terms(expr: &Expr) -> &[Expr] {
    match expr.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(expr),
    }
}

fn split_coefficient(expr: &Expr) -> (BigRational, &[Expr]) {
    match expr.view() {
        ExprView::Rational(value) => (value.clone(), &[]),
        ExprView::Mul([first, rest @ ..]) => first.as_rational().map_or_else(
            || (BigRational::one(), expr.children()),
            |coefficient| (coefficient.clone(), rest),
        ),
        _ => (BigRational::one(), std::slice::from_ref(expr)),
    }
}

fn simplifies_term(existing: &Expr, term: &Expr) -> bool {
    let (a, a_factors) = split_coefficient(existing);
    let (b, b_factors) = split_coefficient(term);
    if b.is_zero() || !same_values(a_factors, b_factors) {
        return false;
    }
    let ratio = &a / &b;
    let bound = -half();
    // At exactly one half the sum only improves when its coefficient changes sign to positive.
    ratio < bound || (ratio == bound && a.is_negative())
}

fn simpler_order(a: &Expr, b: &Expr) -> Ordering {
    match (a.as_rational(), b.as_rational()) {
        (Some(a), Some(b)) => {
            return a
                .denom()
                .cmp(b.denom())
                .then_with(|| a.numer().abs().cmp(&b.numer().abs()))
                .then_with(|| b.cmp(a));
        }
        (Some(_), None) => return Ordering::Less,
        (None, Some(_)) => return Ordering::Greater,
        (None, None) => {}
    }
    if same_value(a, b) {
        return Ordering::Equal;
    }
    let (head_a, head_b) = (head_name(a), head_name(b));
    if head_a != head_b || head_a.is_none() {
        return head_a
            .is_some()
            .cmp(&head_b.is_some())
            .then_with(|| leaf_count(a).cmp(&leaf_count(b)))
            .then_with(|| a.cmp(b));
    }
    a.children()
        .len()
        .cmp(&b.children().len())
        .then_with(|| leaf_count(a).cmp(&leaf_count(b)))
        .then_with(|| {
            a.children()
                .iter()
                .zip(b.children())
                .map(|(a, b)| simpler_order(a, b))
                .find(|order| !order.is_eq())
                .unwrap_or(Ordering::Equal)
        })
        .then_with(|| match (a.view(), b.view()) {
            (ExprView::Pow { exponent: a, .. }, ExprView::Pow { exponent: b, .. }) => {
                a.abs().cmp(&b.abs()).then_with(|| b.cmp(a))
            }
            (
                ExprView::RationalPow { exponent: a, .. },
                ExprView::RationalPow { exponent: b, .. },
            ) => a
                .denom()
                .cmp(b.denom())
                .then_with(|| a.numer().abs().cmp(&b.numer().abs()))
                .then_with(|| b.cmp(a)),
            _ => a.cmp(b),
        })
}

pub(super) fn leaf_count(expr: &Expr) -> usize {
    let own = match expr.view() {
        ExprView::Pow { .. } => 2usize,
        ExprView::RationalPow { .. } => 4,
        ExprView::Rational(value) if !value.is_integer() => 3,
        _ => 1,
    };
    expr.children()
        .iter()
        .map(leaf_count)
        .fold(own, usize::saturating_add)
}

pub(super) fn inverse_head(name: &str, arity: usize) -> bool {
    match name {
        "ArcSin" | "arcsin" | "ArcCos" | "arccos" | "ArcTan" | "arctan" | "ArcCot" | "arccot"
        | "ArcSec" | "arcsec" | "ArcCsc" | "arccsc" => arity <= 1,
        "Log" | "log" | "log_abs" | "ArcSinh" | "arcsinh" | "ArcCosh" | "arccosh" | "ArcTanh"
        | "arctanh" | "ArcCoth" | "arccoth" | "ArcSech" | "arcsech" | "ArcCsch" | "arccsch"
        | "Mods" | "PolyLog" | "D" | "Integrate" | "Sum" | "Product" | "Int" | "Unintegrable"
        | "CannotIntegrate" | "Dif" | "Subst" | "Hypergeometric2F1" | "AppellF1" => true,
        _ => false,
    }
}

#[derive(Clone, Copy)]
enum Part {
    Integer,
    Fractional,
}

fn part(expr: &Expr, scale: Option<&Expr>, kind: Part) -> Expr {
    let unit = Expr::integer(1);
    let scale = scale.unwrap_or(&unit);
    scaled_part(expr, scale, kind).with_conditions(
        expr.domain_conditions()
            .iter()
            .chain(scale.domain_conditions())
            .cloned(),
    )
}

fn scaled_part(expr: &Expr, scale: &Expr, kind: Part) -> Expr {
    if let ExprView::Add(terms) = expr.view() {
        return Expr::add(terms.iter().map(|term| scaled_part(term, scale, kind)));
    }
    if let ExprView::Mul([first, rest]) = expr.view()
        && first.as_rational().is_some()
        && sum_q(rest)
    {
        return scaled_part(rest, &Expr::mul([scale.clone(), first.clone()]), kind);
    }
    if expr.as_rational().is_some() {
        let scaled = normalize(&Expr::mul([scale.clone(), expr.clone()]));
        let Some(value) = scaled.as_rational() else {
            return Expr::apply(
                match kind {
                    Part::Integer => "IntegerPart",
                    Part::Fractional => "FractionalPart",
                },
                [scaled],
            );
        };
        return Expr::from_normalized_rational(match kind {
            Part::Integer => value.trunc(),
            Part::Fractional => value.fract(),
        })
        .with_conditions(scaled.domain_conditions().iter().cloned());
    }
    match kind {
        Part::Integer => Expr::integer(0),
        Part::Fractional => Expr::mul([scale.clone(), expr.clone()]),
    }
}

fn principal_sqrt(expr: &Expr) -> Option<Expr> {
    // RUBI’s formal extraction recognizes the square; use the principal root for ordering.
    if let Some(base) = perfect_square_base(expr) {
        if non_neg_q(&base) {
            return Some(base);
        }
        if non_pos_q(&base) {
            return Some(Expr::mul([Expr::integer(-1), base]));
        }
        return Some(Expr::apply("Abs", [base]));
    }
    let root = Expr::pow_rational(expr.clone(), half()).ok()?;
    Some(symrs::sqrtdenest(&root))
}

fn perfect_square_base(expr: &Expr) -> Option<Expr> {
    square_base(expr).or_else(|| {
        if !matches!(expr.view(), ExprView::Add(_)) {
            return None;
        }
        let factored = simplify(expr, &[], SimplifyGoal::Factor, SimplifyLimits::default()).ok()?;
        square_base(factored.target())
    })
}

fn square_base(expr: &Expr) -> Option<Expr> {
    match expr.view() {
        ExprView::Rational(_) => {
            let root = Expr::pow_rational(expr.clone(), half()).ok()?;
            root.as_rational().is_some().then_some(root)
        }
        ExprView::Pow { base, exponent } if (exponent % 2u8).is_zero() => {
            Expr::pow(base.clone(), exponent / 2u8).ok()
        }
        ExprView::Mul(factors) => factors
            .iter()
            .map(square_base)
            .collect::<Option<Vec<_>>>()
            .map(Expr::mul),
        _ => None,
    }
}

fn fractional_power_factor(expr: &Expr) -> bool {
    match expr.view() {
        ExprView::RationalPow { .. } => true,
        ExprView::Mul(factors) => factors.iter().any(fractional_power_factor),
        _ => false,
    }
}

fn half() -> BigRational {
    BigRational::new(1.into(), 2.into())
}

#[cfg(test)]
mod tests {
    use symrs_core::{DomainCondition, ExactConstant};

    use super::*;

    fn ratio(numerator: i64, denominator: i64) -> Expr {
        Expr::rational(numerator, denominator).expect("nonzero test denominator")
    }

    #[test]
    fn free_q_visits_heads_subexpressions_and_exponents_but_not_guards() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let sum = Expr::add([x.clone(), Expr::integer(1)]);
        let guarded_sum = sum.with_domain_condition(DomainCondition::NonZero(y.clone()));
        let call = Expr::apply("f", [Expr::pow(guarded_sum, 3).unwrap()]);
        let list = Expr::apply("List", [call.clone(), Expr::integer(2)]);
        assert!(!free_q(&list, &x));
        assert!(!free_q(&list, &Expr::symbol("f")));
        assert!(!free_q(&list, &Expr::symbol("Power")));
        assert!(!free_q(&list, &Expr::integer(3)));
        assert!(!free_q(&list, &sum));
        assert!(free_q(&list, &y));
        assert!(free_q(&list, &Expr::apply("List", [])));
        assert!(!free_q(&list, &Expr::apply("List", [x, y])));
        assert!(free_q(&call, &Expr::symbol("ff")));
    }

    #[test]
    fn equality_is_exact_and_neq_is_the_complement() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let left = Expr::mul([
            Expr::add([x.clone(), Expr::integer(1)]),
            Expr::add([x.clone(), Expr::integer(-1)]),
        ]);
        let right = Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(-1)]);
        assert!(eq_q(&left, &right));
        assert!(!ne_q(&left, &right));
        assert!(!eq_q(&x, &y));
        assert!(ne_q(&x, &y));
        assert!(eq_q(
            &Expr::apply("sin", [Expr::integer(0)]),
            &Expr::integer(0)
        ));
        let guarded = Expr::mul([
            left,
            Expr::pow(Expr::add([x.clone(), Expr::integer(-1)]), -1).unwrap(),
        ]);
        assert!(eq_q(&guarded, &Expr::add([x, Expr::integer(1)])));
        let root8 = Expr::pow_rational(Expr::integer(8), half()).unwrap();
        let root2 = Expr::pow_rational(Expr::integer(2), half()).unwrap();
        assert!(eq_q(&root8, &Expr::mul([Expr::integer(2), root2])));
    }

    #[test]
    fn numerical_heads_distinguish_integers_fractions_and_half_integers() {
        let i = Expr::integer(2);
        let h = ratio(-5, 2);
        let r = ratio(1, 3);
        let x = Expr::symbol("x");
        assert!(integer_q(&i));
        assert!(!integers_q(&[]));
        assert!(integers_q(&[i.clone(), Expr::integer(-7)]));
        assert!(!integers_q(&[i.clone(), h.clone()]));
        assert!(rational_q(&i));
        assert!(rational_q(&h));
        assert!(!rational_q(&x));
        assert!(fraction_q(&h));
        assert!(!fraction_q(&i));
        assert!(half_integer_q(&h));
        assert!(!half_integer_q(&r));
        assert!(!half_integer_q(&i));
        assert!(igt_q(&i, &r));
        assert!(!ilt_q(&h, &i));
        assert!(ige_q(&i, &i));
        assert!(ile_q(&i, &ratio(5, 2)));
    }

    #[test]
    fn real_order_is_proved_without_coercing_unknown_or_complex_signs() {
        let zero = Expr::integer(0);
        let x = Expr::symbol("x");
        let square = Expr::pow(x.clone(), 2).unwrap();
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let root = Expr::pow_rational(Expr::integer(2), half()).unwrap();
        assert!(gt_q(&root, &ratio(7, 5)));
        assert!(lt_q(&root, &ratio(3, 2)));
        assert!(pos_q(&Expr::add([root.clone(), Expr::integer(-1)])));
        assert!(neg_q(&Expr::add([root.clone(), Expr::integer(-2)])));
        let root_sum = Expr::add([
            root.clone(),
            Expr::pow_rational(Expr::integer(3), half()).unwrap(),
        ]);
        assert!(gt_q(&root_sum, &Expr::integer(3)));
        assert!(gt_q(&root_sum, &ratio(3_146_264, 1_000_000)));
        assert!(lt_q(&root_sum, &ratio(3_146_265, 1_000_000)));
        assert!(neg_q(&Expr::mul([Expr::integer(-1), root])));
        assert!(non_neg_q(&square));
        assert!(!pos_q(&square));
        assert!(non_neg_q(&zero));
        assert!(non_pos_q(&zero));
        assert!(!pos_q(&x));
        assert!(!neg_q(&x));
        assert!(!non_pos_q(&x));
        assert!(!non_neg_q(&x));
        assert!(!ge_q(&i, &i));
        assert!(!le_q(&i, &zero));
    }

    #[test]
    fn boolean_and_structural_guards_do_not_coerce_nonboolean_atoms() {
        let x = Expr::symbol("x");
        let sum = Expr::add([x.clone(), Expr::integer(1)]);
        let product = Expr::mul([x.clone(), Expr::integer(2)]);
        let root = Expr::pow_rational(x.clone(), half()).unwrap();
        let not_true = Expr::apply("Not", [Expr::symbol("True")]);
        assert!(false_q(&Expr::symbol("False")));
        assert!(!false_q(&not_true));
        assert!(not_q(&not_true));
        assert!(!not_q(&x));
        assert!(sum_q(&sum));
        assert!(!nonsum_q(&sum));
        assert!(nonsum_q(&product));
        assert!(product_q(&product));
        assert!(!product_q(&sum));
        assert!(power_q(&root));
        assert!(power_q(&Expr::pow(x, 2).unwrap()));
    }

    #[test]
    fn simpler_predicates_follow_coefficient_ties_and_numeric_priorities() {
        let x = Expr::symbol("x");
        let negative = Expr::mul([Expr::integer(-1), x.clone()]);
        assert!(sum_simpler_q(
            &negative,
            &Expr::mul([Expr::integer(2), x.clone()])
        ));
        assert!(!sum_simpler_q(
            &x,
            &Expr::mul([Expr::integer(-2), x.clone()])
        ));
        let left = Expr::mul([
            Expr::add([x.clone(), Expr::integer(1)]),
            Expr::add([x.clone(), Expr::integer(-1)]),
        ]);
        let x_squared = Expr::pow(x.clone(), 2).unwrap();
        assert!(sum_simpler_q(
            &left,
            &Expr::mul([Expr::integer(-1), x_squared])
        ));
        assert!(!sum_simpler_q(&Expr::integer(-1), &Expr::integer(1)));
        assert!(simpler_q(&Expr::integer(4), &Expr::integer(-4)));
        assert!(simpler_q(&ratio(9, 2), &ratio(1, 3)));
        assert!(simpler_q(&x, &left));
        assert!(!simpler_q(&left, &left));
        assert!(simpler_sqrt_q(&Expr::integer(4), &ratio(1, 4)));
        assert!(simpler_sqrt_q(&Expr::integer(2), &Expr::integer(-4)));
        assert!(!simpler_sqrt_q(&Expr::integer(2), &Expr::integer(2)));
    }

    #[test]
    fn inverse_function_free_q_only_rejects_relevant_applications() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let log_y = Expr::apply("Log", [y]);
        let arctan2 = Expr::apply("ArcTan", [x.clone(), Expr::integer(1)]);
        let with_log_y = Expr::apply("f", [log_y, arctan2.clone()]);
        let variable = x.as_symbol().unwrap();
        assert!(inverse_function_free_q(&with_log_y, variable));
        assert!(inverse_function_free_q(&arctan2, variable));
        for head in ["ArcTan", "ArcSinh", "Int", "Hypergeometric2F1", "PolyLog"] {
            let call = Expr::apply("f", [Expr::apply(head, [x.clone()])]);
            assert!(!inverse_function_free_q(&call, variable), "{head}");
        }
    }

    #[test]
    fn parts_truncate_toward_zero_and_distribute_only_over_scaled_sums() {
        let x = Expr::symbol("x");
        assert_eq!(int_part(&ratio(-7, 3), None), Expr::integer(-2));
        assert_eq!(frac_part(&ratio(-7, 3), None), ratio(-1, 3));
        let sum = Expr::add([ratio(3, 2), x.clone()]);
        let expr = Expr::mul([ratio(1, 2), sum]);
        let scale = Expr::integer(3);
        assert_eq!(int_part(&expr, Some(&scale)), Expr::integer(2));
        assert_eq!(
            frac_part(&expr, Some(&scale)),
            Expr::add([ratio(1, 4), Expr::mul([ratio(3, 2), x.clone()])]),
        );
        assert_eq!(
            int_part(&Expr::pow(x.clone(), -1).unwrap(), None),
            Expr::integer(0).with_domain_condition(DomainCondition::NonZero(x.clone()))
        );
        assert_eq!(
            int_part(&Expr::integer(2), Some(&x)),
            Expr::apply("IntegerPart", [Expr::mul([Expr::integer(2), x])])
        );
    }

    #[test]
    fn nice_and_perfect_square_are_distinct() {
        let x = Expr::symbol("x");
        let square = Expr::pow(x.clone(), 2).unwrap();
        let expanded = Expr::add([
            square.clone(),
            Expr::mul([Expr::integer(2), x.clone()]),
            Expr::integer(1),
        ]);
        assert!(nice_sqrt_q(&Expr::integer(2)));
        assert!(!perfect_square_q(&Expr::integer(2)));
        assert!(perfect_square_q(&ratio(9, 4)));
        assert!(perfect_square_q(&Expr::integer(0)));
        assert!(!nice_sqrt_q(&Expr::integer(0)));
        assert!(!nice_sqrt_q(&Expr::integer(-4)));
        assert!(!perfect_square_q(&Expr::integer(-4)));
        assert!(nice_sqrt_q(&square));
        assert!(perfect_square_q(&expanded));
        assert!(nice_sqrt_q(&expanded));
        assert!(!nice_sqrt_q(&x));
    }
}
