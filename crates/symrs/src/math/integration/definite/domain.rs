use std::cmp::Ordering;
use std::collections::BTreeSet;

use num_rational::BigRational;
use num_traits::{Signed, Zero};

use crate::math::{
    REAL_POSITIVE_DOMAIN_PREDICATE, RealAlgebraic, RealAlgebraicError, real_roots_with_limits,
};
use crate::{DomainCondition, Expr, Polynomial, RationalFunction, Symbol};

use super::evaluation::evaluate_rational_at;
use super::work::{Calculation, ComputationFailure, WorkMeter, check_rational_function};
use super::{
    DefiniteIntegralDivergence, DefiniteIntegralEndpoint, DefiniteIntegralLimits,
    DefiniteIntegralResourceLimit, DefiniteIntegralUnsupported,
};

pub(super) fn denominator_divergence(
    function: &RationalFunction,
    lower: &BigRational,
    upper: &BigRational,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<Option<DefiniteIntegralDivergence>> {
    let roots = locate_roots(function.denominator(), lower, upper, limits, meter)?;
    Ok(divergence_from_roots(roots))
}

#[derive(Clone, Copy, Default)]
pub(super) struct RootFlags {
    lower: bool,
    upper: bool,
    interior: bool,
    everywhere: bool,
}

pub(super) fn divergence_from_roots(roots: RootFlags) -> Option<DefiniteIntegralDivergence> {
    if roots.interior || roots.everywhere {
        Some(DefiniteIntegralDivergence::InteriorPole)
    } else if roots.lower {
        Some(DefiniteIntegralDivergence::EndpointBlowup {
            endpoint: DefiniteIntegralEndpoint::Lower,
        })
    } else if roots.upper {
        Some(DefiniteIntegralDivergence::EndpointBlowup {
            endpoint: DefiniteIntegralEndpoint::Upper,
        })
    } else {
        None
    }
}

pub(super) fn locate_roots(
    polynomial: &Polynomial,
    lower: &BigRational,
    upper: &BigRational,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<RootFlags> {
    meter.step()?;
    if polynomial.is_zero() {
        return Ok(RootFlags {
            everywhere: true,
            ..RootFlags::default()
        });
    }
    if polynomial.variables().len() > 1 {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::OtherVariables,
        ));
    }
    let roots = real_roots_with_limits(polynomial, limits.real_algebraic)
        .map_err(map_real_algebraic_error)?;
    if roots.is_empty() {
        return Ok(RootFlags::default());
    }
    let lower_root = RealAlgebraic::from_rational_with_limits(lower.clone(), limits.real_algebraic)
        .map_err(map_real_algebraic_error)?;
    let upper_root = RealAlgebraic::from_rational_with_limits(upper.clone(), limits.real_algebraic)
        .map_err(map_real_algebraic_error)?;
    let mut flags = RootFlags::default();
    for root in roots {
        meter.step()?;
        let lower_order = root
            .compare_with_limits(&lower_root, limits.real_algebraic)
            .map_err(map_real_algebraic_error)?;
        let upper_order = root
            .compare_with_limits(&upper_root, limits.real_algebraic)
            .map_err(map_real_algebraic_error)?;
        match lower_order {
            Ordering::Equal => flags.lower = true,
            Ordering::Greater if upper_order == Ordering::Less => flags.interior = true,
            _ => {}
        }
        if upper_order == Ordering::Equal {
            flags.upper = true;
        }
    }
    Ok(flags)
}

pub(super) fn check_conditions_on_interval(
    conditions: &[DomainCondition],
    variable: &Symbol,
    lower: &BigRational,
    upper: &BigRational,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<()> {
    for condition in conditions {
        meter.step()?;
        let valid = match condition {
            DomainCondition::NonZero(argument) => {
                rational_sign_is_constant(argument, variable, lower, upper, limits, meter)?
                    .is_some_and(|(at_lower, at_upper)| !at_lower.is_zero() && !at_upper.is_zero())
            }
            DomainCondition::Predicate { name, args }
                if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE && args.len() == 1 =>
            {
                rational_sign_is_constant(&args[0], variable, lower, upper, limits, meter)?
                    .is_some_and(|(at_lower, at_upper)| {
                        at_lower.is_positive() && at_upper.is_positive()
                    })
            }
            _ => false,
        };
        if !valid {
            return Err(ComputationFailure::Unsupported(
                DefiniteIntegralUnsupported::UncertifiedDomain,
            ));
        }
    }
    Ok(())
}

fn rational_sign_is_constant(
    expression: &Expr,
    variable: &Symbol,
    lower: &BigRational,
    upper: &BigRational,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<Option<(BigRational, BigRational)>> {
    let function = match RationalFunction::from_expr_algebraic(expression) {
        Ok(function) => function,
        Err(_) => return Ok(None),
    };
    check_rational_function(&function, variable, limits)?;
    let denominator_roots = locate_roots(function.denominator(), lower, upper, limits, meter)?;
    let numerator_roots = locate_roots(function.numerator(), lower, upper, limits, meter)?;
    if divergence_from_roots(denominator_roots).is_some()
        || divergence_from_roots(numerator_roots).is_some()
    {
        return Ok(None);
    }
    let at_lower = evaluate_rational_at(&function, variable, lower, limits, meter)?;
    let at_upper = evaluate_rational_at(&function, variable, upper, limits, meter)?;
    Ok(Some((at_lower, at_upper)))
}

pub(super) fn canonicalize_conditions(conditions: &mut Vec<DomainCondition>) {
    let mut unique = BTreeSet::new();
    unique.extend(conditions.drain(..));
    conditions.extend(unique);
}

fn map_real_algebraic_error(error: RealAlgebraicError) -> ComputationFailure {
    match error {
        RealAlgebraicError::ResourceLimit { .. } | RealAlgebraicError::Groebner(_) => {
            ComputationFailure::ResourceLimit(DefiniteIntegralResourceLimit::RealAlgebraic(error))
        }
        _ => ComputationFailure::Unsupported(DefiniteIntegralUnsupported::UncertifiedDomain),
    }
}
