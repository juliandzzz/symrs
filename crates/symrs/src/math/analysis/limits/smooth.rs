//! Certified local limits for quotients of smooth real-analytic expressions.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::math::calculus::{
    REAL_ARCSINH_DOMAIN_PREDICATE, REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE, differentiate,
};
use crate::math::multivariate_series::{
    MultivariateTaylorError, certified_constant_sign, certify_univariate_analytic_at_zero,
    collapse_integer_powers_of_rational_powers, evaluate_univariate_at_zero,
    simplify_centered_constant,
};
use crate::math::special::erf::REAL_ERF_DOMAIN_PREDICATE;
use crate::math::{
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
    REAL_POWER_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
};
use crate::{DomainCondition, Expr, Symbol};

use super::domain::{DomainProof, Side};
use super::quotient::{ComputationError, quotient_form};
use super::{
    CertifiedLimit, GeneralLimitOutcome, LimitCertificate, LimitCertificateEvidence,
    LimitCoordinateChange, LimitLimits, LimitSign, LimitTarget, LimitValue,
};

enum SmoothError {
    Unsupported,
    ResourceLimit,
}

enum SmoothLeading {
    Found {
        order: usize,
        coefficient: Expr,
        sign: i8,
        expanded_through: usize,
    },
    ExactZero,
    Unknown,
}

enum ConditionSign {
    Positive,
    Negative,
    Zero,
    Undefined,
    Unknown,
}

pub(super) fn smooth_quotient_side(
    expression: &Expr,
    variable: &Symbol,
    side: Side,
    target: LimitTarget,
    coordinate_change: LimitCoordinateChange,
    limits: LimitLimits,
    source_conditions: &[DomainCondition],
) -> Option<GeneralLimitOutcome> {
    match certify_smooth_conditions(source_conditions, variable, side, limits) {
        DomainProof::Valid => {}
        DomainProof::Invalid => {
            let failed_condition =
                find_failed_smooth_condition(source_conditions, variable, side, limits);
            return Some(GeneralLimitOutcome::NoApproach(LimitCertificate {
                target,
                coordinate_change,
                evidence: LimitCertificateEvidence::NoApproach {
                    local_side: side.direction(),
                    failed_condition,
                    numerator: None,
                    denominator: None,
                },
            }));
        }
        DomainProof::ResourceLimit => return Some(GeneralLimitOutcome::ResourceLimit),
        DomainProof::Unknown => return None,
    }

    let quotient = match quotient_form(expression, limits) {
        Ok(quotient) => quotient,
        Err(ComputationError::ResourceLimit) => return Some(GeneralLimitOutcome::ResourceLimit),
        Err(ComputationError::Unsupported) => return None,
    };

    let numerator = match smooth_leading_term(&quotient.numerator, variable, limits) {
        Ok(term) => term,
        Err(SmoothError::ResourceLimit) => return Some(GeneralLimitOutcome::ResourceLimit),
        Err(SmoothError::Unsupported) => return None,
    };
    let denominator = match smooth_leading_term(&quotient.denominator, variable, limits) {
        Ok(term) => term,
        Err(SmoothError::ResourceLimit) => return Some(GeneralLimitOutcome::ResourceLimit),
        Err(SmoothError::Unsupported) => return None,
    };

    classify_smooth_ratio(
        numerator,
        denominator,
        side,
        target,
        coordinate_change,
        source_conditions.to_vec(),
    )
}

fn certify_smooth_conditions(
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
        let arguments: Vec<&Expr> = match &condition {
            DomainCondition::NonZero(expression) => vec![expression],
            DomainCondition::Predicate { args, .. } => args.iter().collect(),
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

        let proof = certify_one_smooth_condition(&condition, variable, side, limits);
        match proof {
            DomainProof::Valid => {}
            DomainProof::Invalid => return DomainProof::Invalid,
            DomainProof::ResourceLimit => return DomainProof::ResourceLimit,
            DomainProof::Unknown => {
                if unresolved == DomainProof::Valid {
                    unresolved = DomainProof::Unknown;
                }
            }
        }
    }
    unresolved
}

fn certify_one_smooth_condition(
    condition: &DomainCondition,
    variable: &Symbol,
    side: Side,
    limits: LimitLimits,
) -> DomainProof {
    match condition {
        DomainCondition::NonZero(operand) => {
            proof_from_sign(operand, variable, side, limits, |sign| match sign {
                ConditionSign::Positive | ConditionSign::Negative => DomainProof::Valid,
                ConditionSign::Zero | ConditionSign::Undefined => DomainProof::Invalid,
                ConditionSign::Unknown => DomainProof::Unknown,
            })
        }
        DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
            (REAL_POSITIVE_DOMAIN_PREDICATE, [argument])
            | (REAL_POWER_DOMAIN_PREDICATE, [argument, _]) => {
                proof_from_sign(argument, variable, side, limits, |sign| match sign {
                    ConditionSign::Positive => DomainProof::Valid,
                    ConditionSign::Zero | ConditionSign::Negative | ConditionSign::Undefined => {
                        DomainProof::Invalid
                    }
                    ConditionSign::Unknown => DomainProof::Unknown,
                })
            }
            (RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [argument]) => {
                proof_from_sign(argument, variable, side, limits, |sign| match sign {
                    ConditionSign::Positive | ConditionSign::Zero => DomainProof::Valid,
                    ConditionSign::Negative | ConditionSign::Undefined => DomainProof::Invalid,
                    ConditionSign::Unknown => DomainProof::Unknown,
                })
            }
            (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                let Some(power) = exponent.as_rational() else {
                    return DomainProof::Unknown;
                };
                let even_denom = (power.denom() % BigInt::from(2u8)).is_zero();
                let positive_exp = power.is_positive();
                proof_from_sign(base, variable, side, limits, |sign| {
                    match (even_denom, positive_exp, sign) {
                        (_, _, ConditionSign::Undefined) => DomainProof::Invalid,
                        (_, _, ConditionSign::Unknown) => DomainProof::Unknown,
                        (true, true, ConditionSign::Positive | ConditionSign::Zero) => {
                            DomainProof::Valid
                        }
                        (true, true, ConditionSign::Negative) => DomainProof::Invalid,
                        (true, false, ConditionSign::Positive) => DomainProof::Valid,
                        (true, false, ConditionSign::Zero | ConditionSign::Negative) => {
                            DomainProof::Invalid
                        }
                        (
                            false,
                            true,
                            ConditionSign::Positive | ConditionSign::Zero | ConditionSign::Negative,
                        ) => DomainProof::Valid,
                        (false, false, ConditionSign::Positive | ConditionSign::Negative) => {
                            DomainProof::Valid
                        }
                        (false, false, ConditionSign::Zero) => DomainProof::Invalid,
                    }
                })
            }
            (REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, [argument]) => {
                certify_unit_interval(argument, variable, side, limits, false)
            }
            (REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, [argument]) => {
                certify_unit_interval(argument, variable, side, limits, true)
            }
            (REAL_ARCSINH_DOMAIN_PREDICATE | REAL_ERF_DOMAIN_PREDICATE, [argument]) => {
                proof_from_sign(argument, variable, side, limits, |sign| match sign {
                    ConditionSign::Positive | ConditionSign::Negative | ConditionSign::Zero => {
                        DomainProof::Valid
                    }
                    ConditionSign::Undefined => DomainProof::Invalid,
                    ConditionSign::Unknown => DomainProof::Unknown,
                })
            }
            _ => DomainProof::Unknown,
        },
    }
}

fn certify_unit_interval(
    argument: &Expr,
    variable: &Symbol,
    side: Side,
    limits: LimitLimits,
    closed: bool,
) -> DomainProof {
    let upper_gap = Expr::add([
        Expr::integer(1),
        Expr::mul([Expr::integer(-1), argument.clone()]),
    ]);
    let lower_gap = Expr::add([Expr::integer(1), argument.clone()]);
    let check_gap = |gap: &Expr| {
        proof_from_sign(gap, variable, side, limits, |sign| match sign {
            ConditionSign::Positive => DomainProof::Valid,
            ConditionSign::Zero if closed => DomainProof::Valid,
            ConditionSign::Zero | ConditionSign::Negative | ConditionSign::Undefined => {
                DomainProof::Invalid
            }
            ConditionSign::Unknown => DomainProof::Unknown,
        })
    };
    match (check_gap(&upper_gap), check_gap(&lower_gap)) {
        (DomainProof::Valid, DomainProof::Valid) => DomainProof::Valid,
        (DomainProof::Invalid, _) | (_, DomainProof::Invalid) => DomainProof::Invalid,
        (DomainProof::ResourceLimit, _) | (_, DomainProof::ResourceLimit) => {
            DomainProof::ResourceLimit
        }
        _ => DomainProof::Unknown,
    }
}

fn proof_from_sign(
    expression: &Expr,
    variable: &Symbol,
    side: Side,
    limits: LimitLimits,
    classify: impl FnOnce(ConditionSign) -> DomainProof,
) -> DomainProof {
    match smooth_condition_sign(expression, variable, side, limits) {
        Ok(sign) => classify(sign),
        Err(SmoothError::ResourceLimit) => DomainProof::ResourceLimit,
        Err(SmoothError::Unsupported) => DomainProof::Unknown,
    }
}

fn smooth_condition_sign(
    expression: &Expr,
    variable: &Symbol,
    side: Side,
    limits: LimitLimits,
) -> Result<ConditionSign, SmoothError> {
    let quotient = quotient_form(expression, limits).map_err(map_computation_error)?;
    let numerator = smooth_leading_term(&quotient.numerator, variable, limits)?;
    let denominator = smooth_leading_term(&quotient.denominator, variable, limits)?;
    Ok(match (numerator, denominator) {
        (_, SmoothLeading::ExactZero) => ConditionSign::Undefined,
        (SmoothLeading::ExactZero, SmoothLeading::Found { .. }) => ConditionSign::Zero,
        (
            SmoothLeading::Found {
                order: m, sign: sn, ..
            },
            SmoothLeading::Found {
                order: n, sign: sd, ..
            },
        ) => {
            let mut sign = sn * sd;
            if side == Side::Left && (m % 2 != n % 2) {
                sign = -sign;
            }
            if sign > 0 {
                ConditionSign::Positive
            } else {
                ConditionSign::Negative
            }
        }
        _ => ConditionSign::Unknown,
    })
}

fn find_failed_smooth_condition(
    conditions: &[DomainCondition],
    variable: &Symbol,
    side: Side,
    limits: LimitLimits,
) -> Option<DomainCondition> {
    conditions.iter().find_map(|condition| {
        (certify_smooth_conditions(std::slice::from_ref(condition), variable, side, limits)
            == DomainProof::Invalid)
            .then(|| condition.clone())
    })
}

fn smooth_leading_term(
    expression: &Expr,
    variable: &Symbol,
    limits: LimitLimits,
) -> Result<SmoothLeading, SmoothError> {
    if expression.node_count() > limits.max_expression_nodes {
        return Err(SmoothError::ResourceLimit);
    }
    if expression.as_rational().is_some_and(Zero::is_zero) {
        return Ok(SmoothLeading::ExactZero);
    }
    if expression
        .free_symbols_iter()
        .any(|symbol| symbol != variable)
    {
        return Err(SmoothError::Unsupported);
    }
    let parameter_conditions =
        certify_univariate_analytic_at_zero(expression, variable).map_err(map_taylor_error)?;
    if !parameter_conditions.is_empty() {
        return Err(SmoothError::Unsupported);
    }

    let mut derivative = collapse_integer_powers_of_rational_powers(expression);
    let mut factorial = BigInt::one();
    for order in 0..=limits.max_taylor_order {
        crate::check_cancelled().map_err(|_| SmoothError::ResourceLimit)?;
        if derivative.node_count() > limits.max_expression_nodes {
            return Err(SmoothError::ResourceLimit);
        }
        if derivative.as_rational().is_some_and(Zero::is_zero) {
            return Ok(SmoothLeading::ExactZero);
        }
        let value = evaluate_univariate_at_zero(&derivative, variable).map_err(map_taylor_error)?;
        match certified_constant_sign(&value) {
            Some(Ordering::Greater) => {
                return Ok(SmoothLeading::Found {
                    order,
                    coefficient: scaled_taylor_coefficient(value, &factorial),
                    sign: 1,
                    expanded_through: order,
                });
            }
            Some(Ordering::Less) => {
                return Ok(SmoothLeading::Found {
                    order,
                    coefficient: scaled_taylor_coefficient(value, &factorial),
                    sign: -1,
                    expanded_through: order,
                });
            }
            Some(Ordering::Equal) => {
                if order == limits.max_taylor_order {
                    return Ok(SmoothLeading::Unknown);
                }
                let next =
                    differentiate(&derivative, variable).map_err(|_| SmoothError::Unsupported)?;
                derivative = collapse_integer_powers_of_rational_powers(&next);
                factorial *= order + 1;
            }
            None => return Ok(SmoothLeading::Unknown),
        }
    }
    Ok(SmoothLeading::Unknown)
}

fn scaled_taylor_coefficient(value: Expr, factorial: &BigInt) -> Expr {
    let scaled = if factorial.is_one() {
        value
    } else {
        Expr::mul([
            value,
            Expr::from_normalized_rational(BigRational::new(BigInt::one(), factorial.clone())),
        ])
    };
    simplify_centered_constant(&scaled).without_conditions()
}

fn classify_smooth_ratio(
    numerator: SmoothLeading,
    denominator: SmoothLeading,
    side: Side,
    target: LimitTarget,
    coordinate_change: LimitCoordinateChange,
    checked_domain_conditions: Vec<DomainCondition>,
) -> Option<GeneralLimitOutcome> {
    match (numerator, denominator) {
        (SmoothLeading::ExactZero, SmoothLeading::ExactZero)
        | (SmoothLeading::Found { .. }, SmoothLeading::ExactZero) => {
            Some(GeneralLimitOutcome::NoApproach(LimitCertificate {
                target,
                coordinate_change,
                evidence: LimitCertificateEvidence::NoApproach {
                    local_side: side.direction(),
                    failed_condition: None,
                    numerator: None,
                    denominator: None,
                },
            }))
        }
        (
            SmoothLeading::ExactZero,
            SmoothLeading::Found {
                order,
                coefficient,
                expanded_through,
                ..
            },
        ) => Some(GeneralLimitOutcome::Certified(CertifiedLimit {
            value: LimitValue::Finite(Expr::integer(0)),
            certificate: LimitCertificate {
                target,
                coordinate_change,
                evidence: LimitCertificateEvidence::SmoothQuotientComparison {
                    local_side: side.direction(),
                    numerator_order: None,
                    numerator_coefficient: Expr::integer(0),
                    denominator_order: Some(order),
                    denominator_coefficient: coefficient,
                    expanded_through,
                    checked_domain_conditions,
                },
            },
        })),
        (
            SmoothLeading::Found {
                order: m,
                coefficient: cn,
                sign: sn,
                expanded_through: en,
            },
            SmoothLeading::Found {
                order: n,
                coefficient: cd,
                sign: sd,
                expanded_through: ed,
            },
        ) => {
            let value = match m.cmp(&n) {
                Ordering::Greater => LimitValue::Finite(Expr::integer(0)),
                Ordering::Equal => {
                    let inv_cd = Expr::pow(cd.clone(), -1).ok()?;
                    let ratio = simplify_centered_constant(&Expr::mul([cn.clone(), inv_cd]))
                        .without_conditions();
                    LimitValue::Finite(ratio)
                }
                Ordering::Less => {
                    let mut sign = sn * sd;
                    if side == Side::Left && (m % 2 != n % 2) {
                        sign = -sign;
                    }
                    LimitValue::Infinite(if sign > 0 {
                        LimitSign::Positive
                    } else {
                        LimitSign::Negative
                    })
                }
            };
            Some(GeneralLimitOutcome::Certified(CertifiedLimit {
                value,
                certificate: LimitCertificate {
                    target,
                    coordinate_change,
                    evidence: LimitCertificateEvidence::SmoothQuotientComparison {
                        local_side: side.direction(),
                        numerator_order: Some(m),
                        numerator_coefficient: cn,
                        denominator_order: Some(n),
                        denominator_coefficient: cd,
                        expanded_through: en.max(ed),
                        checked_domain_conditions,
                    },
                },
            }))
        }
        _ => None,
    }
}

fn map_computation_error(error: ComputationError) -> SmoothError {
    match error {
        ComputationError::ResourceLimit => SmoothError::ResourceLimit,
        ComputationError::Unsupported => SmoothError::Unsupported,
    }
}

fn map_taylor_error(error: MultivariateTaylorError) -> SmoothError {
    match error {
        MultivariateTaylorError::Cancelled(_) | MultivariateTaylorError::WorkLimit => {
            SmoothError::ResourceLimit
        }
        _ => SmoothError::Unsupported,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smooth_sign_respects_the_requested_derivative_order() {
        let variable = Symbol::new("x");
        let power = Expr::pow(Expr::symbol("x"), 33).unwrap();
        let sign = |max_taylor_order| {
            smooth_condition_sign(
                &power,
                &variable,
                Side::Left,
                LimitLimits {
                    max_taylor_order,
                    ..LimitLimits::default()
                },
            )
        };
        assert!(matches!(sign(32), Ok(ConditionSign::Unknown)));
        assert!(matches!(sign(33), Ok(ConditionSign::Negative)));
    }

    #[test]
    fn smooth_poles_certify_high_orders_and_side_parity() {
        let variable = Symbol::new("x");
        for order in [33_usize, 64, 127] {
            let pole = Expr::mul([
                Expr::integer(3),
                Expr::pow(Expr::symbol("x"), -BigInt::from(order)).unwrap(),
            ]);
            let result = smooth_quotient_side(
                &pole,
                &variable,
                Side::Left,
                LimitTarget::AtRational {
                    point: BigRational::zero(),
                    direction: Side::Left.direction(),
                },
                LimitCoordinateChange::RationalShift {
                    point: BigRational::zero(),
                },
                LimitLimits {
                    max_taylor_order: order,
                    ..LimitLimits::default()
                },
                pole.domain_conditions(),
            );
            let Some(GeneralLimitOutcome::Certified(limit)) = result else {
                panic!("expected a certified pole at order {order}, got {result:?}");
            };
            let expected = if order % 2 == 0 {
                LimitSign::Positive
            } else {
                LimitSign::Negative
            };
            assert_eq!(limit.value, LimitValue::Infinite(expected));
            assert!(matches!(limit.certificate.evidence,
                LimitCertificateEvidence::SmoothQuotientComparison {
                    denominator_order: Some(n), denominator_coefficient, expanded_through, ..
                } if n == order && expanded_through == order && denominator_coefficient == Expr::integer(1)
            ));
        }
    }
}
