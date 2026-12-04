//! Domain validation and evaluation of exact, possibly infinite, bounds.

use crate::math::{
    Assumptions, Predicate, REAL_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
};
use crate::{DomainCondition, Expr, Symbol};

use super::domain::Interval;
use super::integral::definite_integral_inner;
use super::primitive::{Primitive, integrate_primitive};
use super::work::{
    ComputationFailure, WorkMeter, check_expression_bounds, estimate_rational_degree,
};
use super::{
    DefiniteIntegralBound, DefiniteIntegralError, DefiniteIntegralLimits,
    DefiniteIntegralUnsupported,
};

/// Integrates over exact real bounds, using separate limits at infinite endpoints.
///
/// Integers, rationals, and parameter expressions in the real rational
/// grammar are finite bounds. Provably non-increasing bounds are rejected,
/// while symbolically unordered endpoints use the oriented integral after
/// certification between the endpoints in either order. The returned value
/// carries parameter-only source and bound conditions. Assumptions apply to
/// parameters, not to the integration variable over the interval.
///
/// # Errors
/// Returns a distinct error for proved divergence, unsupported or invalid
/// inputs, and exhausted exact work budgets.
pub fn definite_integral_with_bounds(
    integrand: &Expr,
    variable: &Symbol,
    lower: DefiniteIntegralBound<'_>,
    upper: DefiniteIntegralBound<'_>,
    assumptions: &Assumptions,
) -> Result<Expr, DefiniteIntegralError> {
    let limits = DefiniteIntegralLimits::default();
    let mut meter = WorkMeter::new(limits.integration.max_work);
    check_expression_bounds(integrand, limits, &mut meter)?;
    let (interval_conditions, mut guards): (Vec<_>, Vec<_>) = integrand
        .domain_conditions()
        .iter()
        .cloned()
        .partition(|condition| condition_depends_on(condition, variable));
    for bound in [lower, upper] {
        if let DefiniteIntegralBound::Finite(value) = bound {
            if value.contains_symbol(variable) {
                return Err(DefiniteIntegralUnsupported::VariableInBound.into());
            }
            check_expression_bounds(value, limits, &mut meter)?;
            if estimate_rational_degree(value, limits, &mut meter)?.is_none() {
                return Err(DefiniteIntegralUnsupported::Bounds.into());
            }
            guards.extend(value.domain_conditions().iter().cloned());
        }
    }
    let mut facts = Assumptions::new();
    for (predicate, truth) in assumptions.facts() {
        if !predicate
            .operands()
            .iter()
            .any(|expr| expr.contains_symbol(variable))
        {
            facts.assume(predicate.clone(), truth)?;
        }
    }
    for guard in &guards {
        if let Some(predicate) = guard_predicate(guard) {
            facts.assume(predicate, true)?;
        }
    }
    let interval = Interval {
        lower,
        upper,
        facts: &facts,
        limits,
    };
    interval.check_order()?;
    let interval_conditions = interval.discharge_variable_signs(interval_conditions, variable)?;
    let source = integrand.without_conditions();
    let value = match Primitive::elementary(integrand, variable, &interval, &mut meter)? {
        Some(primitive) => {
            interval.check_conditions(&interval_conditions, variable, &mut meter)?;
            primitive.evaluate(variable, &interval)?
        }
        None => match (lower, upper) {
            (DefiniteIntegralBound::Finite(lower), DefiniteIntegralBound::Finite(upper))
                if let (Some(lower), Some(upper)) = (lower.as_rational(), upper.as_rational()) =>
            {
                let source = source.with_conditions(interval_conditions);
                definite_integral_inner(&source, variable, lower, upper, limits)?
                    .value()
                    .clone()
            }
            _ => integrate_primitive(
                &source,
                &interval_conditions,
                variable,
                &interval,
                &mut meter,
            )?,
        },
    };
    Ok(value.with_conditions(guards))
}

fn condition_depends_on(condition: &DomainCondition, variable: &Symbol) -> bool {
    match condition {
        DomainCondition::NonZero(argument) => argument.contains_symbol(variable),
        DomainCondition::Predicate { args, .. } => args
            .iter()
            .any(|argument| argument.contains_symbol(variable)),
    }
}

fn guard_predicate(condition: &DomainCondition) -> Option<Predicate> {
    match condition {
        DomainCondition::NonZero(value) => Some(Predicate::not_equal(
            value.without_conditions(),
            Expr::integer(0),
        )),
        DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
            (REAL_POSITIVE_DOMAIN_PREDICATE | "real.positive", [value]) => {
                Some(Predicate::positive(value.without_conditions()))
            }
            (REAL_NONNEGATIVE_DOMAIN_PREDICATE, [value]) => {
                Some(Predicate::nonnegative(value.without_conditions()))
            }
            ("real.negative", [value]) => Some(Predicate::negative(value.without_conditions())),
            ("real.nonpositive", [value]) => {
                Some(Predicate::nonpositive(value.without_conditions()))
            }
            ("real.zero", [value]) => Some(Predicate::equal(
                value.without_conditions(),
                Expr::integer(0),
            )),
            ("real.nonzero", [value]) => Some(Predicate::not_equal(
                value.without_conditions(),
                Expr::integer(0),
            )),
            ("algebra.equal", [left, right]) => Some(Predicate::equal(
                left.without_conditions(),
                right.without_conditions(),
            )),
            ("algebra.not_equal", [left, right]) => Some(Predicate::not_equal(
                left.without_conditions(),
                right.without_conditions(),
            )),
            _ => None,
        },
    }
}

impl From<ComputationFailure> for DefiniteIntegralError {
    fn from(error: ComputationFailure) -> Self {
        match error {
            ComputationFailure::Divergent(reason) => Self::Divergent(reason),
            ComputationFailure::Unsupported(reason) => Self::Unsupported(reason),
            ComputationFailure::ResourceLimit(limit) => Self::ResourceLimit(limit),
        }
    }
}
