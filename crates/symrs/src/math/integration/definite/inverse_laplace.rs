use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;

use crate::math::IntegrationResource;
use crate::{DomainCondition, Expr, Polynomial, RationalFunction, Symbol};

use super::laplace::{factorial, laplace_transform_inner};
use super::work::{
    Calculation, ComputationFailure, WorkMeter, check_degree, check_expression_bounds,
    check_expression_variables, check_rational_coefficient, check_rational_function, rational_expr,
    rational_resource_failure, rational_value,
};
use super::{
    DefiniteIntegralLimits, DefiniteIntegralUnsupported, LAPLACE_CONVERGENCE_DOMAIN_PREDICATE,
    LAPLACE_TIME_DOMAIN_PREDICATE, LaplaceTermCertificate, LaplaceTransformCertificate,
    LaplaceTransformDirection, LaplaceTransformValue,
};

pub(super) fn inverse_laplace_inner(
    expression: &Expr,
    frequency: &Symbol,
    time: &Symbol,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<LaplaceTransformValue> {
    check_expression_bounds(expression, limits, meter)?;
    check_expression_variables(expression, frequency)?;
    let function = RationalFunction::from_expr_algebraic(expression).map_err(|_| {
        ComputationFailure::Unsupported(DefiniteIntegralUnsupported::InverseLaplaceInput)
    })?;
    check_rational_function(&function, frequency, limits)?;
    if function.is_zero() {
        if !expression.domain_conditions().is_empty() {
            return Err(ComputationFailure::Unsupported(
                DefiniteIntegralUnsupported::InverseLaplaceInput,
            ));
        }
        let time_condition =
            DomainCondition::predicate(LAPLACE_TIME_DOMAIN_PREDICATE, [Expr::symbol(time.name())]);
        let output = Expr::integer(0).with_domain_condition(time_condition.clone());
        return Ok(LaplaceTransformValue {
            expression: output,
            certificate: LaplaceTransformCertificate {
                direction: LaplaceTransformDirection::InverseOnePole,
                terms: Vec::new(),
                domain_condition: Some(time_condition),
            },
        });
    }
    let denominator = function.denominator();
    if denominator.variables() != [frequency.clone()] {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::InverseLaplaceInput,
        ));
    }
    let degree = polynomial_degree(denominator);
    if degree == 0 {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::InverseLaplaceInput,
        ));
    }
    check_degree(degree as usize, limits)?;
    let next_coefficient = polynomial_coefficient(denominator, frequency, degree - 1);
    let rate = -next_coefficient / BigRational::from_integer(BigInt::from(degree));
    check_rational_coefficient(&rate, limits)?;
    let linear = Polynomial::from_expr(&Expr::add([
        Expr::symbol(frequency.name()),
        rational_expr(-rate.clone()),
    ]))
    .map_err(|_| {
        ComputationFailure::Unsupported(DefiniteIntegralUnsupported::InverseLaplaceInput)
    })?;
    let mut expected_denominator = Polynomial::one();
    for _ in 0..degree {
        meter.step()?;
        expected_denominator = expected_denominator.mul(&linear).map_err(|_| {
            rational_resource_failure(
                IntegrationResource::Degree,
                limits.integration.rational_integration.max_degree,
            )
        })?;
    }
    if expected_denominator != *denominator {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::InverseLaplaceInput,
        ));
    }
    if !inverse_source_conditions_are_supported(expression, &function, frequency, &linear, &rate) {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::InverseLaplaceInput,
        ));
    }
    let numerator_terms = function.numerator().terms().collect::<Vec<_>>();
    if numerator_terms.len() != 1 || numerator_terms[0].0.iter().any(|exponent| *exponent != 0) {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::InverseLaplaceInput,
        ));
    }
    let coefficient = numerator_terms[0].1.clone();
    let time_degree = degree - 1;
    let factorial = factorial(time_degree, meter)?;
    let scale = coefficient.clone() / BigRational::from_integer(factorial.clone());
    check_rational_coefficient(&scale, limits)?;
    let time_expression = Expr::symbol(time.name());
    let power = if time_degree == 0 {
        Expr::integer(1)
    } else {
        Expr::pow(time_expression.clone(), BigInt::from(time_degree)).map_err(|_| {
            ComputationFailure::Unsupported(DefiniteIntegralUnsupported::InverseLaplaceInput)
        })?
    };
    let mut factors = vec![rational_expr(scale), power];
    if !rate.is_zero() {
        factors.push(Expr::apply(
            "exp",
            [Expr::mul([
                rational_expr(rate.clone()),
                time_expression.clone(),
            ])],
        ));
    }
    let unguarded = Expr::mul(factors);
    let forward = laplace_transform_inner(&unguarded, time, frequency, limits, meter)?;
    let forward_function =
        RationalFunction::from_expr_algebraic(forward.expression()).map_err(|_| {
            ComputationFailure::Unsupported(DefiniteIntegralUnsupported::CertificateMismatch)
        })?;
    if forward_function != function {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::CertificateMismatch,
        ));
    }
    let polynomial = Polynomial::from_expr(&Expr::mul([
        rational_expr(coefficient / BigRational::from_integer(factorial)),
        if time_degree == 0 {
            Expr::integer(1)
        } else {
            Expr::pow(time_expression.clone(), BigInt::from(time_degree)).map_err(|_| {
                ComputationFailure::Unsupported(DefiniteIntegralUnsupported::InverseLaplaceInput)
            })?
        },
    ]))
    .map_err(|_| {
        ComputationFailure::Unsupported(DefiniteIntegralUnsupported::CertificateMismatch)
    })?;
    let term = LaplaceTermCertificate {
        polynomial,
        rate: rate.clone(),
    };
    let time_condition =
        DomainCondition::predicate(LAPLACE_TIME_DOMAIN_PREDICATE, [time_expression]);
    let output = unguarded.with_domain_condition(time_condition.clone());
    Ok(LaplaceTransformValue {
        expression: output,
        certificate: LaplaceTransformCertificate {
            direction: LaplaceTransformDirection::InverseOnePole,
            terms: vec![term],
            domain_condition: Some(time_condition),
        },
    })
}

fn inverse_source_conditions_are_supported(
    expression: &Expr,
    function: &RationalFunction,
    frequency: &Symbol,
    linear_factor: &Polynomial,
    rate: &BigRational,
) -> bool {
    expression
        .domain_conditions()
        .iter()
        .all(|condition| match condition {
            DomainCondition::NonZero(argument) => {
                let Ok(condition_function) = RationalFunction::from_expr_algebraic(argument) else {
                    return false;
                };
                polynomial_is_supported_pole_factor(
                    condition_function.numerator(),
                    function.denominator(),
                    linear_factor,
                ) && polynomial_is_supported_pole_factor(
                    condition_function.denominator(),
                    function.denominator(),
                    linear_factor,
                )
            }
            DomainCondition::Predicate { name, args } => {
                name.as_ref() == LAPLACE_CONVERGENCE_DOMAIN_PREDICATE
                    && args.len() == 2
                    && args[0] == Expr::symbol(frequency.name())
                    && rational_value(&args[1]).as_ref() == Some(rate)
            }
        })
        && function
            .numerator()
            .variables()
            .iter()
            .chain(function.denominator().variables())
            .all(|symbol| symbol == frequency)
}

fn polynomial_is_supported_pole_factor(
    polynomial: &Polynomial,
    full_denominator: &Polynomial,
    linear_factor: &Polynomial,
) -> bool {
    if polynomial_is_nonzero_constant(polynomial) || polynomial == full_denominator {
        return true;
    }
    let Ok(ratio) = RationalFunction::new(polynomial.clone(), linear_factor.clone()) else {
        return false;
    };
    polynomial_is_nonzero_constant(ratio.numerator())
        && polynomial_is_nonzero_constant(ratio.denominator())
}

fn polynomial_is_nonzero_constant(polynomial: &Polynomial) -> bool {
    polynomial.variables().is_empty() && !polynomial.is_zero()
}

fn polynomial_degree(polynomial: &Polynomial) -> u32 {
    polynomial
        .terms()
        .map(|(exponents, _)| exponents.iter().copied().max().unwrap_or(0))
        .max()
        .unwrap_or(0)
}

fn polynomial_coefficient(polynomial: &Polynomial, variable: &Symbol, degree: u32) -> BigRational {
    let index = polynomial
        .variables()
        .iter()
        .position(|symbol| symbol == variable);
    polynomial
        .terms()
        .find_map(|(exponents, coefficient)| {
            let exponent = index.map_or(0, |index| exponents[index]);
            (exponent == degree).then(|| coefficient.clone())
        })
        .unwrap_or_else(BigRational::zero)
}
