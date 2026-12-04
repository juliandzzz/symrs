//! Certified limit evaluation at rational points and real infinities.

use std::collections::BTreeSet;

use num_traits::Signed;

use crate::math::{LaurentError, laurent_series};
use crate::{DomainCondition, Expr, ExprView, Symbol};

use super::domain::{DomainProof, Side, certify_conditions, expression_domain_conditions};
use super::gruntz;
use super::local::classify_ratio;
use super::quotient::{ComputationError, LeadingTerm, analyze_quotient};
use super::{
    CertifiedLimit, GeneralLimitOutcome, LimitCertificate, LimitCertificateEvidence,
    LimitCoordinateChange, LimitError, LimitLeadingTerm, LimitLimits, LimitOutcome, LimitSign,
    LimitTarget, LimitValue, RationalContinuityDomainCheck, RationalContinuityHead,
};

pub(super) fn certify_direct_rational_continuity(
    expression: &Expr,
    variable: &Symbol,
    target: &LimitTarget,
) -> Option<(Expr, LimitCertificateEvidence)> {
    let LimitTarget::AtRational { point, .. } = target else {
        return None;
    };
    if !expression.domain_conditions().is_empty() {
        return None;
    }

    let ExprView::Function { function, args } = expression.view() else {
        return None;
    };
    let [argument] = args else {
        return None;
    };
    let argument_value = match argument.view() {
        ExprView::Rational(value) => value.clone(),
        ExprView::Symbol(symbol) if symbol == variable => point.clone(),
        _ => return None,
    };

    let (head, domain_check) = match function.name() {
        "exp" => (
            RationalContinuityHead::Exponential,
            RationalContinuityDomainCheck::ExponentialArgumentIsReal {
                value: argument_value.clone(),
            },
        ),
        "log" if argument_value.is_positive() => (
            RationalContinuityHead::NaturalLogarithm,
            RationalContinuityDomainCheck::LogarithmArgumentIsStrictlyPositive {
                value: argument_value.clone(),
            },
        ),
        "log" => return None,
        _ => return None,
    };
    let value = Expr::apply(
        function.name(),
        [Expr::from_normalized_rational(argument_value)],
    );
    Some((
        value,
        LimitCertificateEvidence::ContinuityAtRationalPoint {
            head,
            argument: (*argument).clone(),
            domain_check,
        },
    ))
}

pub(super) fn asymptotic_side(
    expression: &Expr,
    variable: &Symbol,
    side: Side,
    target: LimitTarget,
    coordinate_change: LimitCoordinateChange,
    limits: LimitLimits,
    source_conditions: &[DomainCondition],
) -> Option<GeneralLimitOutcome> {
    let local_side = side.direction();
    let local_sign = if side == Side::Left { -1 } else { 1 };
    let outcome = match gruntz::analyze(
        expression,
        variable,
        local_sign,
        limits.max_taylor_order,
        limits.max_expression_nodes,
        source_conditions,
    ) {
        Ok(gruntz::Proof::Limit {
            value,
            leading_term,
            remainder_order,
            expanded_through,
            checked_domain_conditions,
            used_singular_scale,
        }) => {
            // Regular compositions at finite points stay in the local continuity grammar.
            if !used_singular_scale && matches!(target, LimitTarget::AtRational { .. }) {
                return None;
            }
            GeneralLimitOutcome::Certified(CertifiedLimit {
                value: match value {
                    gruntz::Value::Finite(value) => LimitValue::Finite(value),
                    gruntz::Value::PositiveInfinity => LimitValue::Infinite(LimitSign::Positive),
                    gruntz::Value::NegativeInfinity => LimitValue::Infinite(LimitSign::Negative),
                },
                certificate: LimitCertificate {
                    target,
                    coordinate_change,
                    evidence: LimitCertificateEvidence::AsymptoticComparison {
                        local_side,
                        parameter: variable.clone(),
                        leading_term,
                        remainder_order,
                        expanded_through,
                        checked_domain_conditions,
                    },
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

pub(super) fn taylor_local_side(
    expression: &Expr,
    variable: &Symbol,
    side: Side,
    target: LimitTarget,
    coordinate_change: LimitCoordinateChange,
    limits: LimitLimits,
    source_conditions: &[DomainCondition],
) -> Result<GeneralLimitOutcome, LimitError> {
    let source_proof = certify_conditions(source_conditions, variable, side, limits);
    if source_proof != DomainProof::Valid {
        return Ok(match source_proof {
            DomainProof::Invalid => GeneralLimitOutcome::NoApproach(LimitCertificate {
                target,
                coordinate_change,
                evidence: LimitCertificateEvidence::NoApproach {
                    local_side: side.direction(),
                    failed_condition: find_failed_condition(
                        source_conditions,
                        variable,
                        side,
                        limits,
                    ),
                    numerator: None,
                    denominator: None,
                },
            }),
            DomainProof::Unknown => GeneralLimitOutcome::Unknown,
            DomainProof::ResourceLimit => GeneralLimitOutcome::ResourceLimit,
            DomainProof::Valid => unreachable!("valid proof was handled above"),
        });
    }

    let analysis = match analyze_quotient(expression, variable, limits) {
        Ok(analysis) => analysis,
        Err(ComputationError::Unsupported) => {
            return match certify_sine_of_laurent_pole(expression, variable, side, limits) {
                Ok(Some(evidence)) => Ok(GeneralLimitOutcome::Certified(CertifiedLimit {
                    value: LimitValue::Divergent,
                    certificate: LimitCertificate {
                        target,
                        coordinate_change,
                        evidence,
                    },
                })),
                Ok(None) | Err(ComputationError::Unsupported) => {
                    Ok(GeneralLimitOutcome::Unsupported)
                }
                Err(ComputationError::ResourceLimit) => Ok(GeneralLimitOutcome::ResourceLimit),
            };
        }
        Err(error) => return Ok(computation_general_outcome(error)),
    };
    let mut conditions = source_conditions.to_vec();
    conditions.extend(analysis.function_conditions.iter().cloned());
    let conditions = conditions.into_iter().collect::<BTreeSet<_>>();
    let conditions = conditions.into_iter().collect::<Vec<_>>();
    let domain_proof = certify_conditions(&conditions, variable, side, limits);
    if domain_proof != DomainProof::Valid {
        return Ok(match domain_proof {
            DomainProof::Invalid => GeneralLimitOutcome::NoApproach(LimitCertificate {
                target,
                coordinate_change,
                evidence: LimitCertificateEvidence::NoApproach {
                    local_side: side.direction(),
                    failed_condition: find_failed_condition(&conditions, variable, side, limits),
                    numerator: None,
                    denominator: None,
                },
            }),
            DomainProof::Unknown => GeneralLimitOutcome::Unknown,
            DomainProof::ResourceLimit => GeneralLimitOutcome::ResourceLimit,
            DomainProof::Valid => unreachable!("valid proof was handled above"),
        });
    }

    if matches!(&analysis.numerator, LeadingTerm::Unknown)
        || matches!(&analysis.denominator, LeadingTerm::Unknown)
    {
        return Ok(GeneralLimitOutcome::Unknown);
    }
    let numerator = limit_leading_term(&analysis.numerator);
    let denominator = limit_leading_term(&analysis.denominator);
    let outcome = classify_ratio(&analysis.numerator, &analysis.denominator, side);
    let evidence = LimitCertificateEvidence::DominantTermComparison {
        local_side: side.direction(),
        numerator: numerator.clone(),
        denominator: denominator.clone(),
        checked_domain_conditions: conditions,
    };
    let certificate = LimitCertificate {
        target,
        coordinate_change,
        evidence,
    };
    match outcome {
        LimitOutcome::Finite(value) => Ok(GeneralLimitOutcome::Certified(CertifiedLimit {
            value: LimitValue::Finite(value),
            certificate,
        })),
        LimitOutcome::PositiveInfinity => Ok(GeneralLimitOutcome::Certified(CertifiedLimit {
            value: LimitValue::Infinite(LimitSign::Positive),
            certificate,
        })),
        LimitOutcome::NegativeInfinity => Ok(GeneralLimitOutcome::Certified(CertifiedLimit {
            value: LimitValue::Infinite(LimitSign::Negative),
            certificate,
        })),
        LimitOutcome::NoApproach => Ok(GeneralLimitOutcome::NoApproach(LimitCertificate {
            target: certificate.target,
            coordinate_change: certificate.coordinate_change,
            evidence: LimitCertificateEvidence::NoApproach {
                local_side: side.direction(),
                failed_condition: None,
                numerator: Some(numerator),
                denominator: Some(denominator),
            },
        })),
        LimitOutcome::Unknown => Ok(GeneralLimitOutcome::Unknown),
        LimitOutcome::Unsupported => {
            match certify_sine_of_laurent_pole(expression, variable, side, limits) {
                Ok(Some(evidence)) => Ok(GeneralLimitOutcome::Certified(CertifiedLimit {
                    value: LimitValue::Divergent,
                    certificate: LimitCertificate {
                        target: certificate.target,
                        coordinate_change: certificate.coordinate_change,
                        evidence,
                    },
                })),
                Ok(None) => Ok(GeneralLimitOutcome::Unsupported),
                Err(ComputationError::ResourceLimit) => Ok(GeneralLimitOutcome::ResourceLimit),
                Err(ComputationError::Unsupported) => Ok(GeneralLimitOutcome::Unsupported),
            }
        }
        LimitOutcome::ResourceLimit => Ok(GeneralLimitOutcome::ResourceLimit),
        LimitOutcome::NoTwoSidedLimit => {
            unreachable!("one-sided limit analysis cannot return a two-sided outcome")
        }
    }
}

pub(super) fn combine_two_sides(
    left: GeneralLimitOutcome,
    right: GeneralLimitOutcome,
    target: LimitTarget,
    coordinate_change: LimitCoordinateChange,
) -> Result<GeneralLimitOutcome, LimitError> {
    match (left, right) {
        (GeneralLimitOutcome::NoApproach(left), GeneralLimitOutcome::NoApproach(right)) => {
            Ok(GeneralLimitOutcome::NoApproach(LimitCertificate {
                target,
                coordinate_change,
                evidence: LimitCertificateEvidence::TwoSidedNoApproach {
                    left: Some(Box::new(left)),
                    right: Some(Box::new(right)),
                },
            }))
        }
        (GeneralLimitOutcome::NoApproach(left), _) => {
            Ok(GeneralLimitOutcome::NoApproach(LimitCertificate {
                target,
                coordinate_change,
                evidence: LimitCertificateEvidence::TwoSidedNoApproach {
                    left: Some(Box::new(left)),
                    right: None,
                },
            }))
        }
        (_, GeneralLimitOutcome::NoApproach(right)) => {
            Ok(GeneralLimitOutcome::NoApproach(LimitCertificate {
                target,
                coordinate_change,
                evidence: LimitCertificateEvidence::TwoSidedNoApproach {
                    left: None,
                    right: Some(Box::new(right)),
                },
            }))
        }
        (GeneralLimitOutcome::Certified(left), GeneralLimitOutcome::Certified(right)) => {
            if left.value != right.value {
                return Err(LimitError::TwoSidedMismatch {
                    left: Box::new(left),
                    right: Box::new(right),
                });
            }

            let evidence = if left.value == LimitValue::Divergent {
                LimitCertificateEvidence::TwoSidedNonLimit {
                    left: Box::new(left.certificate),
                    right: Box::new(right.certificate),
                }
            } else {
                LimitCertificateEvidence::TwoSidedAgreement {
                    left: Box::new(left.certificate),
                    right: Box::new(right.certificate),
                }
            };
            Ok(GeneralLimitOutcome::Certified(CertifiedLimit {
                value: left.value,
                certificate: LimitCertificate {
                    target,
                    coordinate_change,
                    evidence,
                },
            }))
        }
        (left, right) => Ok(incomplete_two_sided_outcome(left, right)),
    }
}

fn incomplete_two_sided_outcome(
    left: GeneralLimitOutcome,
    right: GeneralLimitOutcome,
) -> GeneralLimitOutcome {
    if matches!(left, GeneralLimitOutcome::ResourceLimit)
        || matches!(right, GeneralLimitOutcome::ResourceLimit)
    {
        GeneralLimitOutcome::ResourceLimit
    } else if matches!(left, GeneralLimitOutcome::Unsupported)
        || matches!(right, GeneralLimitOutcome::Unsupported)
    {
        GeneralLimitOutcome::Unsupported
    } else {
        GeneralLimitOutcome::Unknown
    }
}

fn computation_general_outcome(error: ComputationError) -> GeneralLimitOutcome {
    match error {
        ComputationError::Unsupported => GeneralLimitOutcome::Unsupported,
        ComputationError::ResourceLimit => GeneralLimitOutcome::ResourceLimit,
    }
}

fn limit_leading_term(term: &LeadingTerm) -> LimitLeadingTerm {
    match term {
        LeadingTerm::Found {
            order,
            coefficient,
            expanded_through,
        } => LimitLeadingTerm::Nonzero {
            order: *order,
            coefficient: coefficient.clone(),
            expanded_through: *expanded_through,
        },
        LeadingTerm::ExactZero => LimitLeadingTerm::ExactZero,
        LeadingTerm::Unknown => unreachable!("certified classifications have determined terms"),
    }
}

fn find_failed_condition(
    conditions: &[DomainCondition],
    variable: &Symbol,
    side: Side,
    limits: LimitLimits,
) -> Option<DomainCondition> {
    conditions.iter().find_map(|condition| {
        (certify_conditions(std::slice::from_ref(condition), variable, side, limits)
            == DomainProof::Invalid)
            .then(|| condition.clone())
    })
}

fn certify_sine_of_laurent_pole(
    expression: &Expr,
    variable: &Symbol,
    side: Side,
    limits: LimitLimits,
) -> Result<Option<LimitCertificateEvidence>, ComputationError> {
    let ExprView::Function { function, args } = expression.view() else {
        return Ok(None);
    };
    if function.name() != "sin" || args.len() != 1 {
        return Ok(None);
    }
    if args[0].node_count() > limits.max_expression_nodes {
        return Err(ComputationError::ResourceLimit);
    }

    match laurent_series(&args[0], variable, 0) {
        Ok(series) => {
            let Some((&leading_order, leading_coefficient)) =
                series.coefficients().first_key_value()
            else {
                return Ok(None);
            };
            if leading_order >= 0 {
                return Ok(None);
            }
            let mut conditions = expression_domain_conditions(expression);
            conditions.extend(series.domain_conditions().iter().cloned());
            Ok(Some(LimitCertificateEvidence::OscillatoryLaurentPole {
                local_side: side.direction(),
                leading_order,
                leading_coefficient: leading_coefficient.clone(),
                expanded_through: series.order(),
                checked_domain_conditions: conditions.into_iter().collect(),
            }))
        }
        Err(error) if laurent_resource_error(&error) => Err(ComputationError::ResourceLimit),
        _ => Ok(None),
    }
}

fn laurent_resource_error(error: &LaurentError) -> bool {
    matches!(
        error,
        LaurentError::OrderLimitExceeded { .. }
            | LaurentError::PowerLimitExceeded { .. }
            | LaurentError::ExpressionLimitExceeded { .. }
            | LaurentError::ExponentLimitExceeded { .. }
            | LaurentError::TermLimitExceeded { .. }
    )
}
