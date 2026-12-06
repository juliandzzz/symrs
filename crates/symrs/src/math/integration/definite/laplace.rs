use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::math::IntegrationResource;
use crate::{DomainCondition, Expr, ExprView, Polynomial, Symbol};

use super::work::{
    Calculation, ComputationFailure, WorkMeter, check_expression_bounds,
    check_expression_variables, check_rational_coefficient, rational_expr,
    rational_resource_failure,
};
use super::{
    DefiniteIntegralLimits, DefiniteIntegralUnsupported, LAPLACE_CONVERGENCE_DOMAIN_PREDICATE,
    LaplaceTermCertificate, LaplaceTransformCertificate, LaplaceTransformDirection,
    LaplaceTransformValue,
};

pub(super) fn laplace_transform_inner(
    integrand: &Expr,
    time: &Symbol,
    frequency: &Symbol,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<LaplaceTransformValue> {
    check_expression_bounds(integrand, limits, meter)?;
    check_expression_variables(integrand, time)?;
    if !integrand.domain_conditions().is_empty() {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::UncertifiedDomain,
        ));
    }
    let terms = parse_laplace_components(
        integrand,
        time,
        limits.integration.rational_integration.max_degree,
        limits,
        meter,
    )?;
    let expression = laplace_formula(&terms, frequency, limits, meter)?;
    let abscissa = terms.iter().map(|term| term.rate.clone()).max();
    let domain_condition = abscissa.map(|rate| {
        DomainCondition::predicate(
            LAPLACE_CONVERGENCE_DOMAIN_PREDICATE,
            [Expr::symbol(frequency.name()), rational_expr(rate)],
        )
    });
    let expression = domain_condition
        .as_ref()
        .map_or(expression.clone(), |condition| {
            expression.with_domain_condition(condition.clone())
        });
    Ok(LaplaceTransformValue {
        expression,
        certificate: LaplaceTransformCertificate {
            direction: LaplaceTransformDirection::Forward,
            terms,
            domain_condition,
        },
    })
}

fn parse_laplace_components(
    expression: &Expr,
    time: &Symbol,
    maximum_degree: usize,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<Vec<LaplaceTermCertificate>> {
    meter.step()?;
    if let ExprView::Add(terms) = expression.view() {
        let mut components = Vec::new();
        for term in terms {
            components.extend(parse_laplace_components(
                term,
                time,
                maximum_degree,
                limits,
                meter,
            )?);
        }
        return Ok(components);
    }

    let (polynomial_expression, rate) = match expression.view() {
        ExprView::Function { function, args } if function.name() == "exp" && args.len() == 1 => (
            Expr::integer(1),
            parse_exponential_rate(&args[0], time, limits, meter)?,
        ),
        ExprView::Mul(factors) => {
            let mut exponential = None;
            let mut polynomial_factors = Vec::new();
            for factor in factors {
                match factor.view() {
                    ExprView::Function { function, args }
                        if function.name() == "exp" && args.len() == 1 =>
                    {
                        if exponential.is_some() {
                            return Err(ComputationFailure::Unsupported(
                                DefiniteIntegralUnsupported::LaplaceInput,
                            ));
                        }
                        exponential = Some(parse_exponential_rate(&args[0], time, limits, meter)?);
                    }
                    _ => polynomial_factors.push(factor.clone()),
                }
            }
            let rate = exponential.unwrap_or_else(BigRational::zero);
            (Expr::mul(polynomial_factors), rate)
        }
        _ => (expression.clone(), BigRational::zero()),
    };
    let polynomial = Polynomial::from_expr(&polynomial_expression)
        .map_err(|_| ComputationFailure::Unsupported(DefiniteIntegralUnsupported::LaplaceInput))?;
    if polynomial.variables().iter().any(|symbol| symbol != time) {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::OtherVariables,
        ));
    }
    let degree = polynomial
        .terms()
        .map(|(exponents, _)| exponents.iter().copied().max().unwrap_or(0) as usize)
        .max()
        .unwrap_or(0);
    if degree > maximum_degree {
        return Err(rational_resource_failure(
            IntegrationResource::Degree,
            maximum_degree,
        ));
    }
    for (_, coefficient) in polynomial.terms() {
        check_rational_coefficient(coefficient, limits)?;
    }
    if !polynomial.is_zero() {
        meter.step()?;
        Ok(vec![LaplaceTermCertificate { polynomial, rate }])
    } else {
        Ok(Vec::new())
    }
}

fn parse_exponential_rate(
    exponent: &Expr,
    time: &Symbol,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<BigRational> {
    meter.step()?;
    let polynomial = Polynomial::from_expr(exponent)
        .map_err(|_| ComputationFailure::Unsupported(DefiniteIntegralUnsupported::LaplaceInput))?;
    if polynomial.variables().iter().any(|symbol| symbol != time) {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::OtherVariables,
        ));
    }
    let variable_index = polynomial
        .variables()
        .iter()
        .position(|symbol| symbol == time);
    let mut rate = BigRational::zero();
    let mut constant = BigRational::zero();
    for (exponents, coefficient) in polynomial.terms() {
        let degree = variable_index.map_or(0, |index| exponents[index]);
        match degree {
            0 => constant += coefficient,
            1 => rate += coefficient,
            _ => {
                return Err(ComputationFailure::Unsupported(
                    DefiniteIntegralUnsupported::LaplaceInput,
                ));
            }
        }
    }
    if !constant.is_zero() {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::LaplaceInput,
        ));
    }
    check_rational_coefficient(&rate, limits)?;
    Ok(rate)
}

fn laplace_formula(
    terms: &[LaplaceTermCertificate],
    frequency: &Symbol,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<Expr> {
    let mut output_terms = Vec::new();
    for term in terms {
        for (exponents, coefficient) in term.polynomial.terms() {
            meter.step()?;
            let degree = exponents.iter().copied().max().unwrap_or(0);
            let factorial = factorial(degree, meter)?;
            let scaled = coefficient * BigRational::from_integer(factorial);
            check_rational_coefficient(&scaled, limits)?;
            let denominator = Expr::add([
                Expr::symbol(frequency.name()),
                rational_expr(-term.rate.clone()),
            ]);
            let exponent = -(BigInt::from(degree) + BigInt::one());
            let reciprocal = Expr::pow(denominator, exponent).map_err(|_| {
                ComputationFailure::Unsupported(DefiniteIntegralUnsupported::CertificateMismatch)
            })?;
            output_terms.push(Expr::mul([rational_expr(scaled), reciprocal]));
        }
    }
    Ok(Expr::add(output_terms))
}

pub(super) fn factorial(degree: u32, meter: &mut WorkMeter) -> Calculation<BigInt> {
    let mut result = BigInt::one();
    for value in 2..=degree {
        meter.step()?;
        result *= value;
    }
    Ok(result)
}
