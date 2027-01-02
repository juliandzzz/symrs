use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};

use crate::math::{
    IntegrationError, IntegrationReductionResource, IntegrationResource, NativeIntegrationFailure,
    RealAlgebraicError,
};
use crate::{DomainCondition, Expr, ExprView, RationalFunction, Symbol};

use super::{
    DefiniteIntegralDivergence, DefiniteIntegralLimits, DefiniteIntegralResourceLimit,
    DefiniteIntegralUnsupported,
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum ComputationFailure {
    Divergent(DefiniteIntegralDivergence),
    Unsupported(DefiniteIntegralUnsupported),
    ResourceLimit(DefiniteIntegralResourceLimit),
}

pub(super) type Calculation<T> = Result<T, ComputationFailure>;

impl From<DefiniteIntegralUnsupported> for ComputationFailure {
    fn from(reason: DefiniteIntegralUnsupported) -> Self {
        Self::Unsupported(reason)
    }
}

impl From<crate::Cancelled> for ComputationFailure {
    fn from(error: crate::Cancelled) -> Self {
        Self::ResourceLimit(DefiniteIntegralResourceLimit::Cancelled(error))
    }
}

pub(super) struct WorkMeter {
    limit: usize,
    used: usize,
}

impl WorkMeter {
    pub(super) fn new(limit: usize) -> Self {
        Self { limit, used: 0 }
    }

    pub(super) fn step(&mut self) -> Calculation<()> {
        symrs_core::check_cancelled()?;
        if self.used >= self.limit {
            return Err(ComputationFailure::ResourceLimit(
                DefiniteIntegralResourceLimit::Work { limit: self.limit },
            ));
        }
        self.used += 1;
        Ok(())
    }
}

pub(super) fn check_expression_bounds(
    expression: &Expr,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<()> {
    let node_limit = limits.integration.max_expression_nodes;
    let depth_limit = limits.integration.max_expression_depth;
    let coefficient_limit = limits.integration.rational_integration.max_coefficient_bits;
    let power_limit = limits.integration.rational_integration.max_degree;
    let mut stack = vec![(expression, 1usize)];
    for condition in expression.domain_conditions() {
        match condition {
            DomainCondition::NonZero(value) => stack.push((value, 1)),
            DomainCondition::Predicate { args, .. } => {
                stack.extend(args.iter().map(|argument| (argument, 1)));
            }
        }
    }
    let mut nodes = 0usize;
    while let Some((node, depth)) = stack.pop() {
        meter.step()?;
        if nodes >= node_limit {
            return Err(ComputationFailure::ResourceLimit(
                DefiniteIntegralResourceLimit::ExpressionNodes { limit: node_limit },
            ));
        }
        nodes += 1;
        if depth > depth_limit {
            return Err(ComputationFailure::ResourceLimit(
                DefiniteIntegralResourceLimit::ExpressionDepth { limit: depth_limit },
            ));
        }
        match node.view() {
            ExprView::Rational(value) => {
                if rational_coefficient_bits(value) > coefficient_limit {
                    return Err(rational_resource_failure(
                        IntegrationResource::CoefficientBits,
                        usize::try_from(coefficient_limit).unwrap_or(usize::MAX),
                    ));
                }
            }
            ExprView::Symbol(_) => {}
            ExprView::RationalPow { base, .. } => stack.push((base, depth.saturating_add(1))),
            ExprView::Add(children) | ExprView::Mul(children) => {
                stack.extend(
                    children
                        .iter()
                        .map(|child| (child, depth.saturating_add(1))),
                );
            }
            ExprView::Pow { base, exponent } => {
                let magnitude = exponent.abs().to_usize().unwrap_or(usize::MAX);
                if magnitude > power_limit {
                    return Err(rational_resource_failure(
                        IntegrationResource::Degree,
                        power_limit,
                    ));
                }
                stack.push((base, depth.saturating_add(1)));
            }
            ExprView::Function { args, .. } => {
                stack.extend(
                    args.iter()
                        .map(|argument| (argument, depth.saturating_add(1))),
                );
            }
        }
    }
    Ok(())
}

pub(super) fn check_expression_variables(expression: &Expr, variable: &Symbol) -> Calculation<()> {
    let mut other = false;
    expression.visit_unique(|node| {
        if let ExprView::Symbol(symbol) = node.view()
            && symbol != variable
        {
            other = true;
        }
    });
    if other {
        Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::OtherVariables,
        ))
    } else {
        Ok(())
    }
}

pub(super) fn estimate_rational_degree(
    expression: &Expr,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<Option<(usize, usize)>> {
    let maximum = limits.integration.rational_integration.max_degree;
    estimate_rational_degree_inner(expression, maximum, meter)
}

fn estimate_rational_degree_inner(
    expression: &Expr,
    maximum: usize,
    meter: &mut WorkMeter,
) -> Calculation<Option<(usize, usize)>> {
    meter.step()?;
    match expression.view() {
        ExprView::Rational(_) => Ok(Some((0, 0))),
        ExprView::Symbol(_) => Ok(Some((1, 0))),
        ExprView::RationalPow { .. } => Ok(None),
        ExprView::Function { .. } => Ok(None),
        ExprView::Mul(factors) => {
            let mut numerator = 0usize;
            let mut denominator = 0usize;
            for factor in factors {
                let Some((n, d)) = estimate_rational_degree_inner(factor, maximum, meter)? else {
                    return Ok(None);
                };
                numerator = bounded_degree_sum(numerator, n, maximum)?;
                denominator = bounded_degree_sum(denominator, d, maximum)?;
            }
            Ok(Some((numerator, denominator)))
        }
        ExprView::Add(terms) => {
            if terms.is_empty() {
                return Ok(Some((0, 0)));
            }
            let mut parts = Vec::with_capacity(terms.len());
            for term in terms {
                let Some(degree) = estimate_rational_degree_inner(term, maximum, meter)? else {
                    return Ok(None);
                };
                parts.push(degree);
            }
            let denominator = parts.iter().try_fold(0usize, |total, (_, degree)| {
                bounded_degree_sum(total, *degree, maximum)
            })?;
            let mut numerator = 0usize;
            for (term_numerator, term_denominator) in &parts {
                let degree = bounded_degree_sum(
                    *term_numerator,
                    denominator.saturating_sub(*term_denominator),
                    maximum,
                )?;
                numerator = numerator.max(degree);
            }
            Ok(Some((numerator, denominator)))
        }
        ExprView::Pow { base, exponent } => {
            let Some((numerator, denominator)) =
                estimate_rational_degree_inner(base, maximum, meter)?
            else {
                return Ok(None);
            };
            let magnitude = exponent.abs().to_usize().unwrap_or(usize::MAX);
            if magnitude > maximum {
                return Err(rational_resource_failure(
                    IntegrationResource::Degree,
                    maximum,
                ));
            }
            let (n, d) = if exponent.is_negative() {
                (denominator, numerator)
            } else {
                (numerator, denominator)
            };
            let result = n.checked_mul(magnitude).zip(d.checked_mul(magnitude));
            let Some((n, d)) = result else {
                return Err(rational_resource_failure(
                    IntegrationResource::Degree,
                    maximum,
                ));
            };
            if n > maximum || d > maximum {
                return Err(rational_resource_failure(
                    IntegrationResource::Degree,
                    maximum,
                ));
            }
            Ok(Some((n, d)))
        }
    }
}

fn bounded_degree_sum(left: usize, right: usize, maximum: usize) -> Calculation<usize> {
    let Some(sum) = left.checked_add(right) else {
        return Err(rational_resource_failure(
            IntegrationResource::Degree,
            maximum,
        ));
    };
    if sum > maximum {
        Err(rational_resource_failure(
            IntegrationResource::Degree,
            maximum,
        ))
    } else {
        Ok(sum)
    }
}

pub(super) fn check_degree(degree: usize, limits: DefiniteIntegralLimits) -> Calculation<()> {
    let maximum = limits.integration.rational_integration.max_degree;
    if degree > maximum {
        Err(rational_resource_failure(
            IntegrationResource::Degree,
            maximum,
        ))
    } else {
        Ok(())
    }
}

pub(super) fn check_rational_function(
    function: &RationalFunction,
    variable: &Symbol,
    limits: DefiniteIntegralLimits,
) -> Calculation<()> {
    if function
        .numerator()
        .variables()
        .iter()
        .chain(function.denominator().variables())
        .any(|candidate| candidate != variable)
    {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::OtherVariables,
        ));
    }
    for polynomial in [function.numerator(), function.denominator()] {
        let degree = polynomial
            .terms()
            .map(|(exponents, _)| exponents.iter().copied().max().unwrap_or(0) as usize)
            .max()
            .unwrap_or(0);
        check_degree(degree, limits)?;
        for (_, coefficient) in polynomial.terms() {
            if rational_coefficient_bits(coefficient)
                > limits.integration.rational_integration.max_coefficient_bits
            {
                return Err(rational_resource_failure(
                    IntegrationResource::CoefficientBits,
                    usize::try_from(limits.integration.rational_integration.max_coefficient_bits)
                        .unwrap_or(usize::MAX),
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn check_endpoint_bits(
    value: &BigRational,
    limits: DefiniteIntegralLimits,
) -> Calculation<()> {
    if rational_coefficient_bits(value)
        > limits.integration.rational_integration.max_coefficient_bits
    {
        Err(rational_resource_failure(
            IntegrationResource::CoefficientBits,
            usize::try_from(limits.integration.rational_integration.max_coefficient_bits)
                .unwrap_or(usize::MAX),
        ))
    } else {
        Ok(())
    }
}

pub(super) fn check_rational_coefficient(
    value: &BigRational,
    limits: DefiniteIntegralLimits,
) -> Calculation<()> {
    if rational_coefficient_bits(value)
        > limits.integration.rational_integration.max_coefficient_bits
    {
        Err(rational_resource_failure(
            IntegrationResource::CoefficientBits,
            usize::try_from(limits.integration.rational_integration.max_coefficient_bits)
                .unwrap_or(usize::MAX),
        ))
    } else {
        Ok(())
    }
}

fn rational_coefficient_bits(value: &BigRational) -> u64 {
    value.numer().bits().max(value.denom().bits())
}

pub(super) fn rational_value(expression: &Expr) -> Option<BigRational> {
    match expression.view() {
        ExprView::Rational(value) => Some(value.clone()),
        _ => None,
    }
}

pub(super) fn rational_expr(value: BigRational) -> Expr {
    Expr::from_normalized_rational(value)
}

pub(super) fn rational_resource(
    resource: IntegrationResource,
    limit: usize,
) -> DefiniteIntegralResourceLimit {
    DefiniteIntegralResourceLimit::RationalIntegration(IntegrationError::ResourceLimit {
        resource,
        limit: u64::try_from(limit).unwrap_or(u64::MAX),
    })
}

pub(super) fn rational_resource_failure(
    resource: IntegrationResource,
    limit: usize,
) -> ComputationFailure {
    ComputationFailure::ResourceLimit(rational_resource(resource, limit))
}

pub(super) fn map_integration_error(error: IntegrationError) -> ComputationFailure {
    match &error {
        IntegrationError::ResourceLimit { .. } => ComputationFailure::ResourceLimit(
            DefiniteIntegralResourceLimit::RationalIntegration(error),
        ),
        IntegrationError::RealAlgebraic(
            RealAlgebraicError::ResourceLimit { .. } | RealAlgebraicError::Groebner(_),
        ) => ComputationFailure::ResourceLimit(DefiniteIntegralResourceLimit::RationalIntegration(
            error,
        )),
        _ => ComputationFailure::Unsupported(DefiniteIntegralUnsupported::RationalDenominator),
    }
}

pub(super) fn map_native_failure(failure: &NativeIntegrationFailure) -> ComputationFailure {
    match failure {
        NativeIntegrationFailure::ReductionCheck(
            crate::math::ReductionCheckError::ResourceExhausted(resource),
        ) => ComputationFailure::ResourceLimit(
            DefiniteIntegralResourceLimit::IntegrationReduction(*resource),
        ),
        NativeIntegrationFailure::RationalIntegration(error)
            if matches!(
                error,
                IntegrationError::ResourceLimit { .. }
                    | IntegrationError::RealAlgebraic(
                        RealAlgebraicError::ResourceLimit { .. } | RealAlgebraicError::Groebner(_)
                    )
            ) =>
        {
            ComputationFailure::ResourceLimit(DefiniteIntegralResourceLimit::RationalIntegration(
                error.clone(),
            ))
        }
        NativeIntegrationFailure::RecursionDepthExceeded => {
            ComputationFailure::ResourceLimit(DefiniteIntegralResourceLimit::IntegrationReduction(
                IntegrationReductionResource::RecursionDepth,
            ))
        }
        _ => ComputationFailure::Unsupported(DefiniteIntegralUnsupported::Integrand),
    }
}
