//! One-sided exact limit evaluation at zero.

use crate::{Expr, Symbol};

use super::domain::{
    DomainProof, Side, certify_conditions, expression_domain_conditions, ratio_sign_on_side,
};
use super::quotient::{ComputationError, LeadingTerm, QuotientAnalysis, analyze_quotient};
use super::{LimitError, LimitLimits, LimitOutcome};

pub(super) fn limit_one_side(
    expression: &Expr,
    variable: &Symbol,
    side: Side,
    limits: LimitLimits,
) -> Result<LimitOutcome, LimitError> {
    let conditions = expression_domain_conditions(expression);
    let conditions = conditions.into_iter().collect::<Vec<_>>();
    let source_proof = certify_conditions(&conditions, variable, side, limits);
    if source_proof != DomainProof::Valid {
        return Ok(proof_outcome(source_proof).unwrap_or(LimitOutcome::Unknown));
    }
    let analysis = match analyze_quotient(expression, variable, limits) {
        Ok(analysis) => analysis,
        Err(error) => return Ok(computation_outcome(error)),
    };
    Ok(finish_one_side(
        &analysis, expression, variable, side, limits,
    ))
}

pub(super) fn proof_outcome(proof: DomainProof) -> Option<LimitOutcome> {
    match proof {
        DomainProof::Valid => None,
        DomainProof::Invalid => Some(LimitOutcome::NoApproach),
        DomainProof::Unknown => Some(LimitOutcome::Unknown),
        DomainProof::ResourceLimit => Some(LimitOutcome::ResourceLimit),
    }
}

pub(super) fn computation_outcome(error: ComputationError) -> LimitOutcome {
    match error {
        ComputationError::Unsupported => LimitOutcome::Unsupported,
        ComputationError::ResourceLimit => LimitOutcome::ResourceLimit,
    }
}

pub(super) fn finish_one_side(
    analysis: &QuotientAnalysis,
    expression: &Expr,
    variable: &Symbol,
    side: Side,
    limits: LimitLimits,
) -> LimitOutcome {
    let mut conditions = expression_domain_conditions(expression);
    conditions.extend(analysis.function_conditions.iter().cloned());
    let conditions = conditions.into_iter().collect::<Vec<_>>();
    let proof = certify_conditions(&conditions, variable, side, limits);
    if proof != DomainProof::Valid {
        return proof_outcome(proof).unwrap_or(LimitOutcome::Unknown);
    }
    classify_ratio(&analysis.numerator, &analysis.denominator, side)
}

pub(super) fn classify_ratio(
    numerator: &LeadingTerm,
    denominator: &LeadingTerm,
    side: Side,
) -> LimitOutcome {
    match (numerator, denominator) {
        (LeadingTerm::ExactZero, LeadingTerm::Found { .. }) => {
            LimitOutcome::Finite(Expr::integer(0))
        }
        (LeadingTerm::ExactZero, LeadingTerm::ExactZero)
        | (LeadingTerm::Found { .. }, LeadingTerm::ExactZero) => LimitOutcome::NoApproach,
        (LeadingTerm::Unknown, _) | (_, LeadingTerm::Unknown) => LimitOutcome::Unknown,
        (
            LeadingTerm::Found {
                order: numerator_order,
                coefficient: numerator_coefficient,
                ..
            },
            LeadingTerm::Found {
                order: denominator_order,
                coefficient: denominator_coefficient,
                ..
            },
        ) => match numerator_order.cmp(denominator_order) {
            std::cmp::Ordering::Greater => LimitOutcome::Finite(Expr::integer(0)),
            std::cmp::Ordering::Equal => LimitOutcome::Finite(
                Expr::from_rational(numerator_coefficient / denominator_coefficient)
                    .expect("a leading denominator coefficient is nonzero"),
            ),
            std::cmp::Ordering::Less => {
                if ratio_sign_on_side(numerator, denominator, side) > 0 {
                    LimitOutcome::PositiveInfinity
                } else {
                    LimitOutcome::NegativeInfinity
                }
            }
        },
    }
}

pub(super) fn combine_sides(left: LimitOutcome, right: LimitOutcome) -> LimitOutcome {
    if left == LimitOutcome::NoApproach || right == LimitOutcome::NoApproach {
        return LimitOutcome::NoTwoSidedLimit;
    }
    if is_decided(&left) && is_decided(&right) {
        return if left == right {
            left
        } else {
            LimitOutcome::NoTwoSidedLimit
        };
    }
    if left == LimitOutcome::Unsupported || right == LimitOutcome::Unsupported {
        LimitOutcome::Unsupported
    } else if left == LimitOutcome::ResourceLimit || right == LimitOutcome::ResourceLimit {
        LimitOutcome::ResourceLimit
    } else {
        LimitOutcome::Unknown
    }
}

fn is_decided(outcome: &LimitOutcome) -> bool {
    matches!(
        outcome,
        LimitOutcome::Finite(_)
            | LimitOutcome::PositiveInfinity
            | LimitOutcome::NegativeInfinity
            | LimitOutcome::NoTwoSidedLimit
            | LimitOutcome::NoApproach
    )
}
