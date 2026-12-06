use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::Zero;

use crate::{DomainCondition, Expr};

use super::sign::{NEGATIVE_SIGN, POSITIVE_SIGN, ZERO_SIGN, exact_sign_mask, known_sign};
use super::value::{exact_difference_value, exact_rational_value};
use super::{PredicateDecision, Relation};

pub(super) fn decision_for_rational_comparison(ordering: Ordering) -> PredicateDecision {
    match ordering {
        Ordering::Equal => PredicateDecision::True,
        Ordering::Less | Ordering::Greater => PredicateDecision::False,
    }
}

pub(super) fn has_rational_hole(expression: &Expr) -> bool {
    expression
        .domain_conditions()
        .iter()
        .any(|condition| matches!(condition, DomainCondition::NonZero(_)))
}

pub(super) fn operand_domain_conditions_are_preserved(
    left: &Expr,
    right: &Expr,
    difference: &Expr,
) -> bool {
    left.domain_conditions()
        .iter()
        .chain(right.domain_conditions())
        .all(|condition| difference.domain_conditions().contains(condition))
}

pub(super) fn same_domain_conditions(left: &Expr, right: &Expr) -> bool {
    left.domain_conditions().len() == right.domain_conditions().len()
        && left
            .domain_conditions()
            .iter()
            .all(|condition| right.domain_conditions().contains(condition))
}

pub(super) fn compare(left: &Expr, right: &Expr, relation: Relation) -> PredicateDecision {
    match exact_comparison(left, right) {
        Some(ordering) => decision_for_ordering(ordering, relation),
        None => decision_for_sign_masks(exact_sign_mask(left), exact_sign_mask(right), relation),
    }
}

fn decision_for_ordering(ordering: Ordering, relation: Relation) -> PredicateDecision {
    let result = match relation {
        Relation::Greater => ordering == Ordering::Greater,
        Relation::Less => ordering == Ordering::Less,
        Relation::GreaterOrEqual => ordering != Ordering::Less,
        Relation::LessOrEqual => ordering != Ordering::Greater,
    };
    if result {
        PredicateDecision::True
    } else {
        PredicateDecision::False
    }
}
pub(super) fn decision_for_sign_masks(
    left: u8,
    right: u8,
    relation: Relation,
) -> PredicateDecision {
    if left == 0 || right == 0 {
        return PredicateDecision::Unknown;
    }
    let possible = [NEGATIVE_SIGN, ZERO_SIGN, POSITIVE_SIGN];
    let mut all_true = true;
    let mut all_false = true;
    for left_sign in possible.into_iter().filter(|sign| left & sign != 0) {
        for right_sign in possible.into_iter().filter(|sign| right & sign != 0) {
            let Some(ordering) = ordering_for_sign_pair(left_sign, right_sign) else {
                return PredicateDecision::Unknown;
            };
            let result = match relation {
                Relation::Greater => ordering == Ordering::Greater,
                Relation::Less => ordering == Ordering::Less,
                Relation::GreaterOrEqual => ordering != Ordering::Less,
                Relation::LessOrEqual => ordering != Ordering::Greater,
            };
            all_true &= result;
            all_false &= !result;
        }
    }
    if all_true {
        PredicateDecision::True
    } else if all_false {
        PredicateDecision::False
    } else {
        PredicateDecision::Unknown
    }
}

fn ordering_for_sign_pair(left: u8, right: u8) -> Option<Ordering> {
    match (left, right) {
        (NEGATIVE_SIGN, ZERO_SIGN | POSITIVE_SIGN) | (ZERO_SIGN, POSITIVE_SIGN) => {
            Some(Ordering::Less)
        }
        (POSITIVE_SIGN, NEGATIVE_SIGN | ZERO_SIGN) | (ZERO_SIGN, NEGATIVE_SIGN) => {
            Some(Ordering::Greater)
        }
        (ZERO_SIGN, ZERO_SIGN) => Some(Ordering::Equal),
        _ => None,
    }
}

fn exact_comparison(left: &Expr, right: &Expr) -> Option<Ordering> {
    if left == right {
        return Some(Ordering::Equal);
    }
    if let (Some(left), Some(right)) = (exact_rational_value(left), exact_rational_value(right)) {
        return Some(left.cmp(&right));
    }
    if let Some(difference) = exact_difference_value(left, right) {
        return Some(difference.cmp(&BigRational::zero()));
    }
    ordering_from_signs(known_sign(left), known_sign(right))
}

pub(super) fn ordering_from_signs(
    left: Option<Ordering>,
    right: Option<Ordering>,
) -> Option<Ordering> {
    match (left?, right?) {
        (Ordering::Less, Ordering::Equal | Ordering::Greater)
        | (Ordering::Equal, Ordering::Greater) => Some(Ordering::Less),
        (Ordering::Greater, Ordering::Equal | Ordering::Less)
        | (Ordering::Equal, Ordering::Less) => Some(Ordering::Greater),
        _ => None,
    }
}
