//! Real limit evaluation in translated and reciprocal coordinates.

use std::cell::OnceCell;
use std::collections::HashMap;

use crate::{Assumptions, Expr, Symbol, substitute};

use super::asymptotic::asymptotic_side;
use super::continuity::certify_rational_continuity;
use super::domain::{Side, expression_domain_conditions};
use super::general::{combine_two_sides, taylor_local_side};
use super::smooth::smooth_quotient_side;
use super::{
    CertifiedLimit, GeneralLimitOutcome, LimitCertificate, LimitDirection, LimitError, LimitLimits,
    LimitSign, LimitValue, validate_limits,
};
use super::{LimitCoordinateChange, LimitTarget};

/// Computes a bounded exact real limit at a finite point or either infinity.
///
/// Finite points are translated to zero using x = a + h. Infinite targets use
/// x = 1/h, mapping positive infinity to h -> 0+ and negative infinity to
/// h -> 0-. The transformed expression is analyzed by the local exact limit
/// engine, and source domain conditions are structurally substituted and
/// checked on the requested punctured side(s). For finite rational targets,
/// certified continuity on an open neighborhood also handles regular compositions
/// outside the Taylor grammar. A bounded asymptotic comparison handles singular
/// cases mixing exponential, power, and logarithmic scales.
///
/// The result is deliberately typed: exact finite values, signed infinity,
/// proven divergence, missing approaches, unresolved cases, unsupported
/// expressions, and resource exhaustion are distinct. An oscillatory
/// sine or cosine with convergent offset and nonvanishing limiting amplitude
/// is called Divergent only when a Laurent certificate proves its phase has
/// a pole; other unsupported singularities are not guessed.
pub fn limit_at(
    expression: &Expr,
    variable: &Symbol,
    target: LimitTarget,
    limits: LimitLimits,
) -> Result<GeneralLimitOutcome, LimitError> {
    limit_at_with_assumptions(expression, variable, target, limits, &Assumptions::new())
}

/// Computes a bounded real limit under assumptions about the fixed parameters.
/// Facts involving the approach variable are ignored.
pub fn limit_at_with_assumptions(
    expression: &Expr,
    variable: &Symbol,
    target: LimitTarget,
    limits: LimitLimits,
    assumptions: &Assumptions,
) -> Result<GeneralLimitOutcome, LimitError> {
    validate_limits(limits)?;
    if expression.node_count() > limits.max_expression_nodes {
        return Ok(GeneralLimitOutcome::ResourceLimit);
    }
    if expression.domain_conditions().len() > limits.max_expression_nodes {
        return Ok(GeneralLimitOutcome::ResourceLimit);
    }

    let variable_expr = Expr::symbol(variable.name());
    let (replacement, local_direction, coordinate_change) = match &target {
        LimitTarget::AtRational { point, direction } => (
            Expr::add([
                Expr::from_normalized_rational(point.clone()),
                variable_expr.clone(),
            ]),
            *direction,
            LimitCoordinateChange::RationalShift {
                point: point.clone(),
            },
        ),
        LimitTarget::AtExpression { point, direction } => {
            if point.contains_symbol(variable) {
                return Ok(GeneralLimitOutcome::Unsupported);
            }
            (
                Expr::add([point.clone(), variable_expr.clone()]),
                *direction,
                LimitCoordinateChange::ExpressionShift {
                    point: point.clone(),
                },
            )
        }
        LimitTarget::PositiveInfinity => (
            Expr::pow(variable_expr.clone(), -1)?,
            LimitDirection::Right,
            LimitCoordinateChange::ReciprocalAtInfinity {
                direction: LimitSign::Positive,
            },
        ),
        LimitTarget::NegativeInfinity => (
            Expr::pow(variable_expr.clone(), -1)?,
            LimitDirection::Left,
            LimitCoordinateChange::ReciprocalAtInfinity {
                direction: LimitSign::Negative,
            },
        ),
    };
    let transformed = substitute(expression, &HashMap::from([(variable_expr, replacement)]))?;
    let transformed = match &target {
        LimitTarget::AtExpression { point, .. } => {
            transformed.with_conditions(expression_domain_conditions(point))
        }
        _ => transformed,
    };
    if transformed.node_count() > limits.max_expression_nodes {
        return Ok(GeneralLimitOutcome::ResourceLimit);
    }
    if transformed.domain_conditions().len() > limits.max_expression_nodes {
        return Ok(GeneralLimitOutcome::ResourceLimit);
    }

    let continuity_target = target.clone();
    let continuity_coordinate_change = coordinate_change.clone();
    let continuity = OnceCell::new();
    let source_conditions = expression_domain_conditions(&transformed)
        .into_iter()
        .collect::<Vec<_>>();
    let evaluate_side = |side, target: LimitTarget, coordinate_change: LimitCoordinateChange| {
        let failure = match taylor_local_side(
            &transformed,
            variable,
            side,
            target.clone(),
            coordinate_change.clone(),
            limits,
            &source_conditions,
        ) {
            Ok(outcome) => return outcome,
            Err(failure) => failure,
        };
        if failure.may_use_continuity()
            && continuity
                .get_or_init(|| {
                    certify_rational_continuity(expression, variable, &continuity_target)
                })
                .is_some()
        {
            return failure.into_outcome();
        }
        let asymptotic = asymptotic_side(
            &transformed,
            variable,
            side,
            (target.clone(), coordinate_change.clone()),
            limits,
            &source_conditions,
            assumptions,
        );
        if let Some(outcome) = &asymptotic
            && !matches!(
                outcome,
                GeneralLimitOutcome::Unknown | GeneralLimitOutcome::Unsupported
            )
        {
            return outcome.clone();
        }
        if failure.may_use_continuity()
            && let Some(outcome) = smooth_quotient_side(
                &transformed,
                variable,
                side,
                target,
                coordinate_change,
                limits,
                &source_conditions,
            )
        {
            return outcome;
        }
        asymptotic.unwrap_or_else(|| failure.into_outcome())
    };
    let outcome = match local_direction {
        LimitDirection::Both => {
            let left_target = target.clone().with_direction(LimitDirection::Left);
            let right_target = target.clone().with_direction(LimitDirection::Right);
            let left = evaluate_side(Side::Left, left_target, coordinate_change.clone());
            crate::check_cancelled()?;
            let right = evaluate_side(Side::Right, right_target, coordinate_change.clone());
            combine_two_sides(left, right, target, coordinate_change)
        }
        LimitDirection::Left => Ok(evaluate_side(Side::Left, target, coordinate_change)),
        LimitDirection::Right => Ok(evaluate_side(Side::Right, target, coordinate_change)),
    }?;
    crate::check_cancelled()?;

    if matches!(
        &outcome,
        GeneralLimitOutcome::Unknown | GeneralLimitOutcome::Unsupported
    ) && let Some((value, evidence)) = continuity.into_inner().flatten()
    {
        return Ok(GeneralLimitOutcome::Certified(CertifiedLimit {
            value: LimitValue::Finite(value),
            certificate: LimitCertificate {
                target: continuity_target,
                coordinate_change: continuity_coordinate_change,
                evidence,
            },
        }));
    }

    Ok(outcome)
}
