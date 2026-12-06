use std::time::Instant;

use num_rational::BigRational;
use num_traits::Zero;

use crate::{RationalFunction, Symbol};

use super::construction::{IntegrationTerms, construct_integral};
use super::dense_poly::*;
use super::partial_fractions::{
    build_partial_fraction_system, factor_rational_linear_denominator,
    solve_partial_fraction_system, solve_quadratic_partial_fractions,
};
use super::quadratic::{
    recognize_algebraic_quadratic_pair, recognize_positive_even_quadratic_product,
    recognize_quadratic_power, solve_two_quadratic_partial_fractions,
};
use super::{
    IntegrationError, MAX_RATIONAL_INTEGRATION_COEFFICIENT_BITS, MAX_RATIONAL_INTEGRATION_DEGREE,
    MAX_RATIONAL_PARTIAL_FRACTION_DIMENSION, RationalIntegral, RationalIntegrationLimits,
    RationalIntegrationTimings,
};

/// Integrates with caller-selected limits and returns per-stage elapsed times.
pub fn integrate_rational_with_limits_and_timings(
    function: &RationalFunction,
    variable: &Symbol,
    limits: RationalIntegrationLimits,
) -> Result<(RationalIntegral, RationalIntegrationTimings), IntegrationError> {
    validate_limits(limits)?;
    let mut timings = RationalIntegrationTimings::default();
    let stage_start = Instant::now();
    let numerator = dense_from_polynomial(function.numerator(), variable, limits)?;
    let denominator = dense_from_polynomial(function.denominator(), variable, limits)?;
    let (polynomial_part, proper_part) = numerator.div_rem(&denominator)?;
    check_dense_coefficients(&polynomial_part, limits)?;
    check_dense_coefficients(&proper_part, limits)?;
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
    let quadratic_power = match recognize_quadratic_power(&denominator, variable, limits) {
        Ok(quadratic_power) => quadratic_power,
        // Preserve the existing direct c*Q'/Q shortcut for nonsquare radii;
        // the new quadratic-power class itself requires rational r > 0.
        Err(IntegrationError::UnsupportedDenominator) if logarithmic_derivative.is_some() => None,
        Err(error) => return Err(error),
    };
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
    let factors = factor_rational_linear_denominator(&denominator, variable, limits)?;
    timings.factor_extraction = factor_start.elapsed();
    let setup_start = Instant::now();
    let system = build_partial_fraction_system(&proper_part, &denominator, &factors, limits)?;
    timings.partial_fraction_setup = setup_start.elapsed();
    let solve_start = Instant::now();
    let coefficients = solve_partial_fraction_system(&system, limits)?;
    timings.coefficient_solving = solve_start.elapsed();
    let construction_start = Instant::now();
    let integral = construct_integral(
        &polynomial_part,
        IntegrationTerms::Linear {
            factors: &factors,
            coefficients: &coefficients,
        },
        function,
        variable,
        limits,
    )?;
    timings.antiderivative_construction = construction_start.elapsed();
    let certification_start = Instant::now();
    integral.verify_derivative(function)?;
    timings.derivative_certification = certification_start.elapsed();
    Ok((integral, timings))
}

fn validate_limits(limits: RationalIntegrationLimits) -> Result<(), IntegrationError> {
    if limits.max_degree > MAX_RATIONAL_INTEGRATION_DEGREE
        || limits.max_partial_fraction_dimension > MAX_RATIONAL_PARTIAL_FRACTION_DIMENSION
        || limits.max_coefficient_bits == 0
        || limits.max_coefficient_bits > MAX_RATIONAL_INTEGRATION_COEFFICIENT_BITS
    {
        Err(IntegrationError::InvalidLimits)
    } else {
        Ok(())
    }
}

fn recognize_logarithmic_derivative(
    proper_part: &UniPoly,
    denominator: &UniPoly,
) -> Option<(BigRational, UniPoly)> {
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
