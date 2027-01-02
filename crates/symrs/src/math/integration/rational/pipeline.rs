use std::time::Instant;

use num_rational::BigRational;
use num_traits::Zero;

use crate::{RationalFunction, Symbol, UniPolynomial};

use super::construction::{
    IntegrationTerms, check_rational_function_coefficients, construct_integral,
};
use super::quadratic::{
    recognize_algebraic_quadratic_pair, recognize_positive_even_quadratic_product,
    recognize_quadratic_power, solve_quadratic_partial_fractions,
    solve_two_quadratic_partial_fractions,
};
use super::{
    IntegrationError, IntegrationResource, RationalIntegral, RationalIntegrationLimits,
    RationalIntegrationTimings, dense_from_polynomial, hermite, lrt, resource_limit,
};

/// Integrates with caller-selected limits and returns per-stage elapsed times.
pub fn integrate_rational_with_limits_and_timings(
    function: &RationalFunction,
    variable: &Symbol,
    limits: RationalIntegrationLimits,
) -> Result<(RationalIntegral, RationalIntegrationTimings), IntegrationError> {
    if limits.max_coefficient_bits == 0 {
        return Err(IntegrationError::InvalidLimits);
    }
    let mut timings = RationalIntegrationTimings::default();
    let stage_start = Instant::now();
    let numerator = dense_from_polynomial(function.numerator(), variable, limits)?;
    let denominator = dense_from_polynomial(function.denominator(), variable, limits)?;
    let (polynomial_part, proper_part) = numerator
        .try_div_rem(&denominator)?
        .ok_or(IntegrationError::PolynomialDivisionByZero)?;
    limits.check_bits(polynomial_part.coefficient_bits())?;
    limits.check_bits(proper_part.coefficient_bits())?;
    timings.denominator_processing = stage_start.elapsed();
    if proper_part.is_zero() {
        let construction_start = Instant::now();
        let integral = construct_integral(
            &polynomial_part,
            IntegrationTerms::PolynomialOnly,
            function,
            variable,
            limits,
        )?;
        timings.antiderivative_construction = construction_start.elapsed();
        let certification_start = Instant::now();
        integral.verify_derivative(function)?;
        timings.derivative_certification = certification_start.elapsed();
        return Ok((integral, timings));
    }

    let logarithmic_derivative = recognize_logarithmic_derivative(&proper_part, &denominator);
    let factor_start = Instant::now();
    let quadratic_power = recognize_quadratic_power(&denominator, limits)?;
    timings.factor_extraction = factor_start.elapsed();
    if let Some(quadratic_power) = quadratic_power {
        let solve_start = Instant::now();
        let coefficients =
            solve_quadratic_partial_fractions(&proper_part, &quadratic_power, limits)?;
        timings.coefficient_solving = solve_start.elapsed();
        let construction_start = Instant::now();
        let integral = construct_integral(
            &polynomial_part,
            IntegrationTerms::Quadratic {
                coefficients: &coefficients,
                evidence: &quadratic_power,
            },
            function,
            variable,
            limits,
        )?;
        timings.antiderivative_construction = construction_start.elapsed();
        let certification_start = Instant::now();
        integral.verify_derivative(function)?;
        timings.derivative_certification = certification_start.elapsed();
        return Ok((integral, timings));
    }

    if let Some((coefficient, argument)) = logarithmic_derivative {
        let construction_start = Instant::now();
        let integral = construct_integral(
            &polynomial_part,
            IntegrationTerms::LogarithmicDerivative {
                coefficient,
                argument,
            },
            function,
            variable,
            limits,
        )?;
        timings.antiderivative_construction = construction_start.elapsed();
        let certification_start = Instant::now();
        integral.verify_derivative(function)?;
        timings.derivative_certification = certification_start.elapsed();
        return Ok((integral, timings));
    }

    let factor_start = Instant::now();
    if proper_part.degree() == Some(0)
        && let Some((first, second)) =
            recognize_positive_even_quadratic_product(&denominator, limits)?
    {
        timings.factor_extraction = factor_start.elapsed();
        let solve_start = Instant::now();
        let partials =
            solve_two_quadratic_partial_fractions(&proper_part, &first, &second, limits)?;
        timings.coefficient_solving = solve_start.elapsed();
        let construction_start = Instant::now();
        let integral = construct_integral(
            &polynomial_part,
            IntegrationTerms::QuadraticFactors {
                partials: &partials,
            },
            function,
            variable,
            limits,
        )?;
        timings.antiderivative_construction = construction_start.elapsed();
        let certification_start = Instant::now();
        integral.verify_derivative(function)?;
        timings.derivative_certification = certification_start.elapsed();
        return Ok((integral, timings));
    }
    if let Some(pair) = recognize_algebraic_quadratic_pair(&proper_part, &denominator, limits)? {
        timings.factor_extraction = factor_start.elapsed();
        let construction_start = Instant::now();
        let integral = construct_integral(
            &polynomial_part,
            IntegrationTerms::AlgebraicQuadraticPair { evidence: &pair },
            function,
            variable,
            limits,
        )?;
        timings.antiderivative_construction = construction_start.elapsed();
        let certification_start = Instant::now();
        integral.verify_derivative(function)?;
        timings.derivative_certification = certification_start.elapsed();
        return Ok((integral, timings));
    }
    if denominator
        .degree()
        .is_some_and(|degree| degree > limits.max_partial_fraction_dimension)
    {
        return Err(resource_limit(
            IntegrationResource::PartialFractionDimension,
            limits.max_partial_fraction_dimension as u64,
        ));
    }
    timings.factor_extraction = factor_start.elapsed();
    let setup_start = Instant::now();
    let decomposition = symrs_algebra::partial_fraction_decomposition(function, variable)?;
    timings.partial_fraction_setup = setup_start.elapsed();
    let solve_start = Instant::now();
    let (primitive, simple) = hermite::reduce(&decomposition.terms, variable, limits)?;
    timings.coefficient_solving = solve_start.elapsed();
    let construction_start = Instant::now();
    let mut integral = construct_integral(
        &polynomial_part,
        IntegrationTerms::PolynomialOnly,
        function,
        variable,
        limits,
    )?;
    *integral.rational_part = integral.rational_part.add(&primitive)?;
    check_rational_function_coefficients(&integral.rational_part, limits)?;
    for fraction in simple {
        lrt::integrate(&mut integral, fraction, limits)?;
    }
    timings.antiderivative_construction = construction_start.elapsed();
    let certification_start = Instant::now();
    integral.verify_derivative(function)?;
    timings.derivative_certification = certification_start.elapsed();
    Ok((integral, timings))
}

fn recognize_logarithmic_derivative(
    proper_part: &UniPolynomial,
    denominator: &UniPolynomial,
) -> Option<(BigRational, UniPolynomial)> {
    let degree = denominator.degree()?;
    let derivative = denominator.derivative();
    if derivative.degree() != proper_part.degree() {
        return None;
    }
    let coefficient = proper_part.leading_coefficient()? / derivative.leading_coefficient()?;
    if degree > 0 && !coefficient.is_zero() && derivative.scale(&coefficient) == *proper_part {
        Some((coefficient, denominator.clone()))
    } else {
        None
    }
}
