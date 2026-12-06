//! Converts exact asymptotic comparisons into real limit certificates.

use crate::{Assumptions, DomainCondition, Expr, Symbol};

use super::domain::Side;
use super::gruntz;
use super::{
    CertifiedLimit, GeneralLimitOutcome, LimitCertificate, LimitCertificateEvidence,
    LimitCoordinateChange, LimitLimits, LimitSign, LimitTarget, LimitValue,
};

pub(super) fn asymptotic_side(
    expression: &Expr,
    variable: &Symbol,
    side: Side,
    target_and_coordinate: (LimitTarget, LimitCoordinateChange),
    limits: LimitLimits,
    source_conditions: &[DomainCondition],
    assumptions: &Assumptions,
) -> Option<GeneralLimitOutcome> {
    let (target, coordinate_change) = target_and_coordinate;
    let local_side = side.direction();
    let local_sign = if side == Side::Left { -1 } else { 1 };
    let outcome = match gruntz::analyze(
        expression,
        variable,
        local_sign,
        limits.max_taylor_order,
        limits.max_expression_nodes,
        source_conditions,
        assumptions,
    ) {
        Ok(gruntz::Proof::Limit {
            value,
            leading_term,
            remainder_order,
            expanded_through,
            checked_domain_conditions,
            used_asymptotic_path,
            exponential_argument,
        }) => {
            // Regular compositions at finite points stay in the local continuity grammar.
            if !used_asymptotic_path && matches!(target, LimitTarget::AtRational { .. }) {
                return None;
            }
            let comparison = LimitCertificateEvidence::AsymptoticComparison {
                local_side,
                parameter: variable.clone(),
                leading_term,
                remainder_order,
                expanded_through,
                checked_domain_conditions,
            };
            let evidence = if exponential_argument {
                LimitCertificateEvidence::ExponentialGrowth {
                    argument_comparison: Box::new(comparison),
                }
            } else {
                comparison
            };
            let value = match value {
                gruntz::Value::Finite(value) => LimitValue::Finite(value),
                gruntz::Value::PositiveInfinity => LimitValue::Infinite(LimitSign::Positive),
                gruntz::Value::NegativeInfinity => LimitValue::Infinite(LimitSign::Negative),
            };
            GeneralLimitOutcome::Certified(CertifiedLimit {
                value,
                certificate: LimitCertificate {
                    target,
                    coordinate_change,
                    evidence,
                },
            })
        }
        Ok(gruntz::Proof::NoApproach(condition)) => {
            GeneralLimitOutcome::NoApproach(LimitCertificate {
                target,
                coordinate_change,
                evidence: LimitCertificateEvidence::NoApproach {
                    local_side,
                    failed_condition: Some(condition),
                    numerator: None,
                    denominator: None,
                },
            })
        }
        Err(gruntz::Failure::ResourceLimit) => GeneralLimitOutcome::ResourceLimit,
        Err(gruntz::Failure::Unknown | gruntz::Failure::NeedMoreTerms) => {
            GeneralLimitOutcome::Unknown
        }
        Err(gruntz::Failure::Unsupported | gruntz::Failure::OutsideDomain) => return None,
    };
    Some(outcome)
}
