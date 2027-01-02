//! Certification of source and function domain conditions on one punctured side.

use std::collections::BTreeSet;

use num_traits::Signed;

use crate::math::{REAL_POSITIVE_DOMAIN_PREDICATE, REAL_POWER_DOMAIN_PREDICATE};
use crate::{DomainCondition, Expr, ExprView, Symbol};

use super::LimitDirection;
use super::LimitLimits;
use super::quotient::{ComputationError, LeadingTerm, leading_term, quotient_form};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Side {
    Left,
    Right,
}

impl Side {
    pub(super) fn direction(self) -> LimitDirection {
        match self {
            Self::Left => LimitDirection::Left,
            Self::Right => LimitDirection::Right,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DomainProof {
    Valid,
    Invalid,
    Unknown,
    ResourceLimit,
}

pub(super) fn expression_domain_conditions(expression: &Expr) -> BTreeSet<DomainCondition> {
    let mut conditions = expression
        .domain_conditions()
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>();
    expression.visit_unique(|node| {
        if let ExprView::Function { function, args } = node.view() {
            if function.name() == "log" && args.len() == 1 {
                conditions.insert(DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [args[0].clone()],
                ));
            } else if function.name() == "real_power" && args.len() == 2 {
                conditions.insert(DomainCondition::predicate(
                    REAL_POWER_DOMAIN_PREDICATE,
                    [args[0].clone(), args[1].clone()],
                ));
            }
        }
    });
    conditions
}

pub(super) fn certify_conditions(
    initial: &[DomainCondition],
    variable: &Symbol,
    side: Side,
    limits: LimitLimits,
) -> DomainProof {
    if initial.len() > limits.max_expression_nodes {
        return DomainProof::ResourceLimit;
    }
    let mut pending = initial.iter().cloned().collect::<BTreeSet<_>>();
    let mut checked = BTreeSet::new();
    let mut unresolved = DomainProof::Valid;

    while let Some(condition) = pending.iter().next().cloned() {
        if crate::check_cancelled().is_err() {
            return DomainProof::ResourceLimit;
        }
        pending.remove(&condition);
        if !checked.insert(condition.clone()) {
            continue;
        }
        let (predicate, arguments): (Option<&str>, Vec<&Expr>) = match &condition {
            DomainCondition::NonZero(expression) => (None, vec![expression]),
            DomainCondition::Predicate { name, args } => {
                (Some(name.as_ref()), args.iter().collect())
            }
        };
        for argument in &arguments {
            pending.extend(
                argument
                    .domain_conditions()
                    .iter()
                    .filter(|guard| !checked.contains(*guard))
                    .cloned(),
            );
            if pending.len().saturating_add(checked.len()) > limits.max_expression_nodes {
                return DomainProof::ResourceLimit;
            }
        }

        let proof = if predicate.is_none() {
            prove_nonzero(arguments[0], variable, limits, &mut pending)
        } else if (predicate == Some(REAL_POSITIVE_DOMAIN_PREDICATE) && arguments.len() == 1)
            || (predicate == Some(REAL_POWER_DOMAIN_PREDICATE) && arguments.len() == 2)
        {
            prove_positive(arguments[0], variable, side, limits, &mut pending)
        } else {
            DomainProof::Unknown
        };
        match proof {
            DomainProof::Valid => {}
            DomainProof::Invalid => return DomainProof::Invalid,
            DomainProof::Unknown => {
                if unresolved == DomainProof::Valid {
                    unresolved = DomainProof::Unknown;
                }
            }
            DomainProof::ResourceLimit => unresolved = DomainProof::ResourceLimit,
        }
    }
    unresolved
}

fn prove_nonzero(
    expression: &Expr,
    variable: &Symbol,
    limits: LimitLimits,
    pending: &mut BTreeSet<DomainCondition>,
) -> DomainProof {
    match condition_ratio(expression, variable, limits, pending) {
        Ok((LeadingTerm::ExactZero, _)) | Ok((_, LeadingTerm::ExactZero)) => DomainProof::Invalid,
        Ok((LeadingTerm::Found { .. }, LeadingTerm::Found { .. })) => DomainProof::Valid,
        Ok((LeadingTerm::Unknown, _)) | Ok((_, LeadingTerm::Unknown)) => DomainProof::Unknown,
        Err(error) => proof_from_computation(error),
    }
}

fn prove_positive(
    expression: &Expr,
    variable: &Symbol,
    side: Side,
    limits: LimitLimits,
    pending: &mut BTreeSet<DomainCondition>,
) -> DomainProof {
    match condition_ratio(expression, variable, limits, pending) {
        Ok((LeadingTerm::ExactZero, _)) | Ok((_, LeadingTerm::ExactZero)) => DomainProof::Invalid,
        Ok((numerator @ LeadingTerm::Found { .. }, denominator @ LeadingTerm::Found { .. })) => {
            if ratio_sign_on_side(&numerator, &denominator, side) > 0 {
                DomainProof::Valid
            } else {
                DomainProof::Invalid
            }
        }
        Ok((LeadingTerm::Unknown, _)) | Ok((_, LeadingTerm::Unknown)) => DomainProof::Unknown,
        Err(error) => proof_from_computation(error),
    }
}

// Conditions discovered inside guard expressions are added for recursive certification.
fn condition_ratio(
    expression: &Expr,
    variable: &Symbol,
    limits: LimitLimits,
    pending: &mut BTreeSet<DomainCondition>,
) -> Result<(LeadingTerm, LeadingTerm), ComputationError> {
    let quotient = quotient_form(expression, limits)?;
    let (numerator, numerator_conditions) = leading_term(&quotient.numerator, variable, limits)?;
    let (denominator, denominator_conditions) =
        leading_term(&quotient.denominator, variable, limits)?;
    pending.extend(numerator_conditions);
    pending.extend(denominator_conditions);
    Ok((numerator, denominator))
}

pub(super) fn ratio_sign_on_side(
    numerator: &LeadingTerm,
    denominator: &LeadingTerm,
    side: Side,
) -> i8 {
    let (
        LeadingTerm::Found {
            order: m,
            coefficient: a,
            ..
        },
        LeadingTerm::Found {
            order: n,
            coefficient: b,
            ..
        },
    ) = (numerator, denominator)
    else {
        return 0;
    };
    let mut sign = if a.is_positive() == b.is_positive() {
        1
    } else {
        -1
    };
    if side == Side::Left && (m % 2 != n % 2) {
        sign = -sign;
    }
    sign
}

fn proof_from_computation(error: ComputationError) -> DomainProof {
    match error {
        ComputationError::Unsupported => DomainProof::Unknown,
        ComputationError::ResourceLimit => DomainProof::ResourceLimit,
    }
}
