//! Exact primitives and the finite or one-sided evaluation of their values.

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::math::{
    GeneralLimitOutcome, LimitLimits, LimitTarget, LimitValue, Predicate, PredicateDecision,
    integrate_rational_with_limits, limit_at, real_power, simplify_elementary,
};
use crate::{DomainCondition, ExactConstant, Expr, ExprView, Polynomial, Symbol, substitute};

use super::domain::{Interval, rational_function};
use super::integral::{
    arctangent_primitive, filter_removable_rational_conditions, is_arctangent_family,
};
use super::work::{
    Calculation, WorkMeter, check_expression_bounds, estimate_rational_degree,
    map_integration_error,
};
use super::{
    DefiniteIntegralBound, DefiniteIntegralDivergence, DefiniteIntegralEndpoint,
    DefiniteIntegralError, DefiniteIntegralResourceLimit, DefiniteIntegralUnsupported,
};

pub(super) enum Primitive {
    Expression(Expr),
    PositivePower {
        coefficient: Expr,
        exponent: Expr,
        guards: Vec<DomainCondition>,
    },
}

impl Primitive {
    pub(super) fn elementary(
        source: &Expr,
        variable: &Symbol,
        interval: &Interval<'_>,
        meter: &mut WorkMeter,
    ) -> Result<Option<Self>, DefiniteIntegralError> {
        let factors = match source.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(source),
        };
        if let Some(exponent) = factors.iter().find_map(|factor| match factor.view() {
            ExprView::RationalPow { base, exponent } if base.as_symbol() == Some(variable) => {
                Some(exponent.clone())
            }
            ExprView::Function {
                function,
                args: [base],
            } if matches!(function.name(), "sqrt" | "Sqrt")
                && base.as_symbol() == Some(variable) =>
            {
                Some(BigRational::new(1.into(), 2.into()))
            }
            _ => None,
        }) && factors
            .iter()
            .filter(|factor| factor.contains_symbol(variable))
            .count()
            == 1
        {
            if !exponent.denom().bit(0) && !interval.nonnegative() {
                return Err(DefiniteIntegralUnsupported::UncertifiedDomain.into());
            }
            let primitive = crate::math::cert::integrate_formal(source, variable)
                .map_err(super::integral::map_formal_error)?;
            return Ok(Some(Self::Expression(
                primitive.expression().without_conditions(),
            )));
        }
        if let Some((index, exponent)) =
            factors
                .iter()
                .enumerate()
                .find_map(|(index, factor)| match factor.view() {
                    ExprView::Function {
                        function,
                        args: [base, exponent],
                    } if function.name() == "real_power"
                        && base.as_symbol() == Some(variable)
                        && !exponent.contains_symbol(variable) =>
                    {
                        Some((index, exponent))
                    }
                    _ => None,
                })
        {
            let coefficient = Expr::mul(
                factors
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != index)
                    .map(|(_, factor)| factor.clone()),
            );
            if coefficient.contains_symbol(variable)
                || estimate_rational_degree(&coefficient, interval.limits, meter)?.is_none()
                || estimate_rational_degree(exponent, interval.limits, meter)?.is_none()
            {
                return Err(DefiniteIntegralUnsupported::Integrand.into());
            }
            if !interval.strictly_positive() {
                return Err(DefiniteIntegralUnsupported::UncertifiedDomain.into());
            }
            return Ok(Some(positive_power_primitive(
                coefficient,
                exponent,
                variable,
                interval,
            )?));
        }
        if let ExprView::Function {
            function,
            args: [phase],
        } = source.view()
            && function.name() == "exp"
        {
            let slope = affine_slope(phase, variable, interval, meter)?;
            let primitive = if slope.is_zero() {
                Expr::mul([Expr::symbol(variable.name()), source.clone()])
            } else {
                Expr::mul([
                    Expr::from_normalized_rational(slope.recip()),
                    source.clone(),
                ])
            };
            return Ok(Some(Self::Expression(primitive)));
        }
        Ok(None)
    }

    pub(super) fn evaluate(
        &self,
        variable: &Symbol,
        interval: &Interval<'_>,
    ) -> Result<Expr, DefiniteIntegralError> {
        let lower = self.endpoint(
            interval.lower,
            DefiniteIntegralEndpoint::Lower,
            variable,
            interval,
        );
        if matches!(lower, Err(DefiniteIntegralError::Divergent(_))) {
            return lower;
        }
        let upper = self.endpoint(
            interval.upper,
            DefiniteIntegralEndpoint::Upper,
            variable,
            interval,
        );
        if matches!(upper, Err(DefiniteIntegralError::Divergent(_))) {
            return upper;
        }
        Ok(upper? - lower?)
    }

    pub(super) fn endpoint(
        &self,
        bound: DefiniteIntegralBound<'_>,
        endpoint: DefiniteIntegralEndpoint,
        variable: &Symbol,
        interval: &Interval<'_>,
    ) -> Result<Expr, DefiniteIntegralError> {
        match (self, bound) {
            (Self::Expression(expression), DefiniteIntegralBound::Finite(point)) => {
                let value = substitute(
                    expression,
                    &HashMap::from([(Expr::symbol(variable.name()), point.clone())]),
                )?;
                let value = normalize_endpoint(value, interval);
                let value = crate::math::combine_fractional_powers(&value, Some(interval.facts));
                Ok(simplify_elementary(&value)?)
            }
            (Self::Expression(expression), _) => {
                infinite_limit(expression, bound, endpoint, variable, interval)
            }
            (
                Self::PositivePower {
                    coefficient,
                    exponent,
                    guards,
                },
                DefiniteIntegralBound::Finite(point),
            ) => {
                let power = if point.as_rational().is_some_and(Zero::is_zero) {
                    if interval
                        .facts
                        .decide(&Predicate::positive(exponent.clone()))
                        != PredicateDecision::True
                    {
                        return Err(DefiniteIntegralUnsupported::EndpointLimit { endpoint }.into());
                    }
                    Expr::integer(0)
                } else if point.as_rational().is_some_and(One::is_one) {
                    Expr::integer(1)
                } else {
                    real_power(point.clone(), exponent.clone())
                };
                Ok(Expr::mul([coefficient.clone(), power]).with_conditions(guards.iter().cloned()))
            }
            (
                Self::PositivePower {
                    coefficient,
                    exponent,
                    ..
                },
                DefiniteIntegralBound::PositiveInfinity,
            ) => {
                if interval
                    .facts
                    .decide(&Predicate::negative(exponent.without_conditions()))
                    == PredicateDecision::True
                    || interval.facts.decide(&Predicate::equal(
                        coefficient.without_conditions(),
                        Expr::integer(0),
                    )) == PredicateDecision::True
                {
                    Ok(Expr::integer(0))
                } else if interval
                    .facts
                    .decide(&Predicate::positive(exponent.without_conditions()))
                    == PredicateDecision::True
                    && interval.facts.decide(&Predicate::not_equal(
                        coefficient.without_conditions(),
                        Expr::integer(0),
                    )) == PredicateDecision::True
                {
                    Err(DefiniteIntegralDivergence::InfiniteEndpoint { endpoint }.into())
                } else {
                    Err(DefiniteIntegralUnsupported::EndpointLimit { endpoint }.into())
                }
            }
            (Self::PositivePower { .. }, DefiniteIntegralBound::NegativeInfinity) => {
                unreachable!("positive-power primitive requires a positive interval")
            }
        }
    }
}

pub(super) fn integrate_primitive(
    source: &Expr,
    source_conditions: &[DomainCondition],
    variable: &Symbol,
    interval: &Interval<'_>,
    meter: &mut WorkMeter,
) -> Result<Expr, DefiniteIntegralError> {
    let function = rational_function(source, variable, interval, meter)?;
    if let Some(reason) = interval.pole(function.denominator(), meter)? {
        return Err(reason.into());
    }
    let source_conditions = filter_removable_rational_conditions(source_conditions, variable)?;
    interval.check_conditions(&source_conditions, variable, meter)?;
    let primitive = if is_arctangent_family(&function, variable) {
        arctangent_primitive(&function, variable)?
    } else {
        let integral = integrate_rational_with_limits(
            &function,
            variable,
            interval.limits.integration.rational_integration,
        )
        .map_err(map_integration_error)?;
        integral
            .verify_derivative(&function)
            .map_err(map_integration_error)?;
        for requirement in integral.domain_requirements() {
            if interval.pole(requirement, meter)?.is_some() {
                return Err(DefiniteIntegralUnsupported::UncertifiedDomain.into());
            }
        }
        integral
            .to_expr()
            .map_err(|_| DefiniteIntegralUnsupported::EndpointValue)?
    };
    check_expression_bounds(&primitive, interval.limits, meter)?;
    interval.check_conditions(primitive.domain_conditions(), variable, meter)?;
    Primitive::Expression(primitive.without_conditions()).evaluate(variable, interval)
}

fn positive_power_primitive(
    coefficient: Expr,
    exponent: &Expr,
    variable: &Symbol,
    interval: &Interval<'_>,
) -> Result<Primitive, DefiniteIntegralError> {
    // For t > 0, t^p integrates to t^(p+1)/(p+1) unless p+1 = 0.
    let exponent = exponent + Expr::integer(1);
    let degree = exponent.without_conditions();
    let regular = interval
        .facts
        .decide(&Predicate::not_equal(degree.clone(), Expr::integer(0)));
    if regular == PredicateDecision::False {
        let log = Expr::apply("log", [Expr::symbol(variable.name())]);
        return Ok(Primitive::Expression(Expr::mul([coefficient, log])));
    }
    let reciprocal = match degree.view() {
        ExprView::Mul(factors) => Expr::mul(
            factors
                .iter()
                .map(|factor| Expr::pow(factor.clone(), -1))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        _ => Expr::pow(degree.clone(), -1)?,
    };
    let coefficient = Expr::mul([coefficient, reciprocal]).without_conditions();
    let guards = if regular == PredicateDecision::Unknown {
        vec![DomainCondition::NonZero(degree)]
    } else {
        Vec::new()
    };
    Ok(Primitive::PositivePower {
        coefficient,
        exponent,
        guards,
    })
}

fn affine_slope(
    phase: &Expr,
    variable: &Symbol,
    interval: &Interval<'_>,
    meter: &mut WorkMeter,
) -> Calculation<BigRational> {
    if estimate_rational_degree(phase, interval.limits, meter)?.is_none() {
        return Err(DefiniteIntegralUnsupported::Integrand.into());
    }
    let phase = Polynomial::from_expr(&phase.without_conditions())
        .map_err(|_| DefiniteIntegralUnsupported::Integrand)?;
    if phase.variables().is_empty() {
        return Ok(BigRational::zero());
    }
    if phase.variables() != [variable.clone()] || phase.terms().any(|(degree, _)| degree[0] > 1) {
        return Err(DefiniteIntegralUnsupported::Integrand.into());
    }
    Ok(phase
        .terms()
        .find(|(degree, _)| degree[0] == 1)
        .map_or_else(BigRational::zero, |(_, c)| c.clone()))
}

fn normalize_endpoint(value: Expr, interval: &Interval<'_>) -> Expr {
    if let ExprView::Function {
        function,
        args: [argument],
    } = value.view()
        && function.name() == "ArcTan"
        && argument.as_rational().is_some_and(Zero::is_zero)
    {
        return Expr::integer(0).with_conditions(value.domain_conditions().iter().cloned());
    }
    if let ExprView::Function {
        function,
        args: [argument],
    } = value.view()
        && function.name() == "log_abs"
    {
        let plain = argument.without_conditions();
        let positive_argument = if interval.facts.decide(&Predicate::positive(plain.clone()))
            == PredicateDecision::True
        {
            argument.clone()
        } else if interval.facts.decide(&Predicate::negative(plain)) == PredicateDecision::True {
            -argument
        } else {
            return value;
        };
        return Expr::apply("log", [positive_argument]);
    }
    value
}

fn infinite_limit(
    expression: &Expr,
    bound: DefiniteIntegralBound<'_>,
    endpoint: DefiniteIntegralEndpoint,
    variable: &Symbol,
    interval: &Interval<'_>,
) -> Result<Expr, DefiniteIntegralError> {
    let (target, sign) = match bound {
        DefiniteIntegralBound::NegativeInfinity => (LimitTarget::NegativeInfinity, -1),
        DefiniteIntegralBound::PositiveInfinity => (LimitTarget::PositiveInfinity, 1),
        DefiniteIntegralBound::Finite(_) => {
            unreachable!("one-sided infinite limit requires infinity")
        }
    };
    if let ExprView::Function {
        function,
        args: [argument],
    } = expression.view()
        && argument.as_symbol() == Some(variable)
    {
        match function.name() {
            "ArcTan" => {
                return Ok(Expr::mul([
                    Expr::rational(sign, 2)?,
                    Expr::exact_constant(ExactConstant::Pi),
                ]));
            }
            "log_abs" => {
                return Err(DefiniteIntegralDivergence::InfiniteEndpoint { endpoint }.into());
            }
            _ => {}
        }
    }
    let limits = LimitLimits {
        max_expression_nodes: interval.limits.integration.max_expression_nodes,
        ..LimitLimits::default()
    };
    match limit_at(expression, variable, target, limits)? {
        GeneralLimitOutcome::Certified(result) => match result.value {
            LimitValue::Finite(value) => Ok(value),
            LimitValue::Infinite(_) | LimitValue::Divergent => {
                Err(DefiniteIntegralDivergence::InfiniteEndpoint { endpoint }.into())
            }
        },
        GeneralLimitOutcome::NoApproach(_)
        | GeneralLimitOutcome::Unknown
        | GeneralLimitOutcome::Unsupported => {
            Err(DefiniteIntegralUnsupported::EndpointLimit { endpoint }.into())
        }
        GeneralLimitOutcome::ResourceLimit => {
            Err(DefiniteIntegralResourceLimit::EndpointLimit { endpoint }.into())
        }
    }
}
