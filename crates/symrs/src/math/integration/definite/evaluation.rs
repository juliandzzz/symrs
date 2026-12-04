use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use crate::math::IntegrationResource;
use crate::{Expr, ExprView, RationalFunction, Symbol};

use super::work::{
    Calculation, ComputationFailure, WorkMeter, check_rational_coefficient, rational_expr,
    rational_resource_failure, rational_value,
};
use super::{DefiniteIntegralLimits, DefiniteIntegralUnsupported};

pub(super) fn endpoint_difference(
    antiderivative: &Expr,
    variable: &Symbol,
    lower: &BigRational,
    upper: &BigRational,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<Expr> {
    let at_upper = evaluate_expression_at(antiderivative, variable, upper, limits, meter)?;
    let at_lower = evaluate_expression_at(antiderivative, variable, lower, limits, meter)?;
    Ok(Expr::add([
        at_upper,
        Expr::mul([Expr::integer(-1), at_lower]),
    ]))
}

fn evaluate_expression_at(
    expression: &Expr,
    variable: &Symbol,
    point: &BigRational,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<Expr> {
    meter.step()?;
    match expression.view() {
        ExprView::Rational(value) => Ok(rational_expr(value.clone())),
        ExprView::Symbol(symbol) if symbol == variable => Ok(rational_expr(point.clone())),
        ExprView::Symbol(_) => Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::EndpointValue,
        )),
        ExprView::RationalPow { .. } => Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::EndpointValue,
        )),
        ExprView::Add(terms) => {
            let mut values = Vec::with_capacity(terms.len());
            for term in terms {
                values.push(evaluate_expression_at(
                    term, variable, point, limits, meter,
                )?);
            }
            Ok(Expr::add(values))
        }
        ExprView::Mul(factors) => {
            let mut values = Vec::with_capacity(factors.len());
            for factor in factors {
                values.push(evaluate_expression_at(
                    factor, variable, point, limits, meter,
                )?);
            }
            Ok(Expr::mul(values))
        }
        ExprView::Pow { base, exponent } => {
            let max_power = limits.integration.rational_integration.max_degree;
            let magnitude = exponent
                .abs()
                .to_usize()
                .ok_or_else(|| rational_resource_failure(IntegrationResource::Degree, max_power))?;
            if magnitude > max_power {
                return Err(rational_resource_failure(
                    IntegrationResource::Degree,
                    max_power,
                ));
            }
            let base = evaluate_expression_at(base, variable, point, limits, meter)?;
            if let Some(value) = rational_value(&base) {
                if exponent.is_negative() && value.is_zero() {
                    return Err(ComputationFailure::Unsupported(
                        DefiniteIntegralUnsupported::EndpointValue,
                    ));
                }
                let power = u32::try_from(magnitude).map_err(|_| {
                    rational_resource_failure(IntegrationResource::Degree, max_power)
                })?;
                let value = if exponent.is_negative() {
                    BigRational::new(value.denom().pow(power), value.numer().pow(power))
                } else {
                    BigRational::new(value.numer().pow(power), value.denom().pow(power))
                };
                check_rational_coefficient(&value, limits)?;
                Ok(rational_expr(value))
            } else {
                Expr::pow(base, exponent.clone()).map_err(|_| {
                    ComputationFailure::Unsupported(DefiniteIntegralUnsupported::EndpointValue)
                })
            }
        }
        ExprView::Function { function, args } if args.len() == 1 => {
            let argument = evaluate_expression_at(&args[0], variable, point, limits, meter)?;
            let Some(value) = rational_value(&argument) else {
                return Err(ComputationFailure::Unsupported(
                    DefiniteIntegralUnsupported::EndpointValue,
                ));
            };
            match function.name() {
                "log" if value.is_positive() => {
                    if value.is_one() {
                        Ok(Expr::integer(0))
                    } else {
                        Ok(Expr::apply("log", [argument]))
                    }
                }
                "log_abs" if !value.is_zero() => {
                    if value.abs().is_one() {
                        Ok(Expr::integer(0))
                    } else {
                        Ok(Expr::log_abs(argument))
                    }
                }
                "ArcTan" => {
                    if value.is_zero() {
                        Ok(Expr::integer(0))
                    } else {
                        Ok(Expr::arctan(argument))
                    }
                }
                "exp" => Ok(Expr::apply("exp", [argument])),
                _ => Err(ComputationFailure::Unsupported(
                    DefiniteIntegralUnsupported::EndpointValue,
                )),
            }
        }
        ExprView::Function { .. } => Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::EndpointValue,
        )),
    }
}

pub(super) fn evaluate_rational_at(
    function: &RationalFunction,
    variable: &Symbol,
    point: &BigRational,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<BigRational> {
    meter.step()?;
    let values = HashMap::from([(variable.clone(), point.clone())]);
    let result = function
        .evaluate(&values)
        .map_err(|_| ComputationFailure::Unsupported(DefiniteIntegralUnsupported::EndpointValue))?;
    check_rational_coefficient(&result, limits)?;
    Ok(result)
}
