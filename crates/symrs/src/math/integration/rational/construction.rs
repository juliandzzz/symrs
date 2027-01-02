use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::{Expr, Polynomial, RationalFunction, Symbol, UniPolynomial};

use super::quadratic::{
    AlgebraicQuadraticPair, QuadraticPartialFraction, QuadraticPower,
    inverse_quadratic_radius_expr, quadratic_radius_expr,
};
use super::{
    ArcTanTerm, IntegrationError, LogAbsTerm, RationalIntegral, RationalIntegrationLimits,
    check_coefficient, dense_from_polynomial,
};

pub(super) enum IntegrationTerms<'a> {
    PolynomialOnly,
    LogarithmicDerivative {
        coefficient: BigRational,
        argument: UniPolynomial,
    },
    Quadratic {
        coefficients: &'a [BigRational],
        evidence: &'a QuadraticPower,
    },
    QuadraticFactors {
        partials: &'a [QuadraticPartialFraction],
    },
    AlgebraicQuadraticPair {
        evidence: &'a AlgebraicQuadraticPair,
    },
}

pub(super) fn construct_integral(
    polynomial_part: &UniPolynomial,
    terms: IntegrationTerms<'_>,
    function: &RationalFunction,
    variable: &Symbol,
    limits: RationalIntegrationLimits,
) -> Result<RationalIntegral, IntegrationError> {
    let integrated = UniPolynomial::from_coefficients(
        std::iter::once(BigRational::zero()).chain(
            polynomial_part
                .coefficients()
                .iter()
                .enumerate()
                .map(|(degree, coefficient)| coefficient / BigInt::from(degree + 1)),
        ),
    );
    let mut rational_part = RationalFunction::from_polynomial(integrated.to_polynomial(variable));
    let mut logarithmic_terms = Vec::new();
    let mut arctangent_terms = Vec::new();
    let mut domain_requirements = Vec::new();
    let positive_quadratic = match &terms {
        IntegrationTerms::Quadratic { evidence, .. } => Some(*evidence),
        _ => None,
    };
    let algebraic_quadratic_pair = match &terms {
        IntegrationTerms::AlgebraicQuadraticPair { evidence } => Some(*evidence),
        _ => None,
    };
    if polynomial_has_positive_degree(function.denominator())
        && !positive_quadratic.map_or(Ok(false), |evidence| {
            evidence.proves_denominator(function.denominator(), variable)
        })?
        && !algebraic_quadratic_pair.map_or(Ok(false), |evidence| {
            evidence.proves_denominator(function.denominator(), variable)
        })?
    {
        domain_requirements.push(function.denominator().clone());
    }

    match terms {
        IntegrationTerms::PolynomialOnly => {}
        IntegrationTerms::Quadratic {
            coefficients,
            evidence,
        } => {
            integrate_quadratic_partial_fractions(
                coefficients,
                evidence,
                variable,
                limits,
                &mut rational_part,
                &mut logarithmic_terms,
                &mut arctangent_terms,
            )?;
        }
        IntegrationTerms::QuadraticFactors { partials } => {
            for partial in partials {
                let first_log = logarithmic_terms.len();
                let coefficients = [
                    partial.linear_coefficient.clone(),
                    partial.constant_coefficient.clone(),
                ];
                integrate_quadratic_partial_fractions(
                    &coefficients,
                    &partial.evidence,
                    variable,
                    limits,
                    &mut rational_part,
                    &mut logarithmic_terms,
                    &mut arctangent_terms,
                )?;
                for term in &mut logarithmic_terms[first_log..] {
                    term.positive_argument = false;
                    insert_nonzero_requirement(&mut domain_requirements, term.argument.clone());
                }
            }
        }
        IntegrationTerms::AlgebraicQuadraticPair { evidence } => {
            if !evidence.is_valid_shape() {
                return Err(IntegrationError::PartialFractionFailure);
            }
        }
        IntegrationTerms::LogarithmicDerivative {
            coefficient,
            argument,
        } => {
            if !coefficient.is_zero() {
                let argument = argument.to_polynomial(variable);
                insert_nonzero_requirement(&mut domain_requirements, argument.clone());
                logarithmic_terms.push(LogAbsTerm {
                    coefficient,
                    argument,
                    positive_argument: false,
                });
            }
        }
    }

    check_rational_function_coefficients(&rational_part, limits)?;
    Ok(RationalIntegral {
        variable: variable.clone(),
        rational_part: Box::new(rational_part),
        logarithmic_terms,
        arctangent_terms,
        domain_requirements,
        logarithmic_traces: Vec::new(),
        positive_quadratic: positive_quadratic.map(|evidence| Box::new(evidence.clone())),
        algebraic_quadratic_pair: algebraic_quadratic_pair.cloned(),
    })
}

fn integrate_quadratic_partial_fractions(
    coefficients: &[BigRational],
    quadratic: &QuadraticPower,
    variable: &Symbol,
    limits: RationalIntegrationLimits,
    rational_part: &mut RationalFunction,
    logarithmic_terms: &mut Vec<LogAbsTerm>,
    arctangent_terms: &mut Vec<ArcTanTerm>,
) -> Result<(), IntegrationError> {
    if quadratic.exponent == 0 || quadratic.exponent.checked_mul(2) != Some(coefficients.len()) {
        return Err(IntegrationError::PartialFractionFailure);
    }
    let centered = quadratic.centered_variable.to_polynomial(variable);
    let denominator = quadratic.quadratic.to_polynomial(variable);
    let mut common_denominator = UniPolynomial::one();
    let mut rational_numerator = UniPolynomial::zero();
    let mut integral_power_rational_numerator = UniPolynomial::zero();
    let mut integral_power_arctan = BigRational::one();
    let mut arctan_coefficient = BigRational::zero();

    for order in 1..=quadratic.exponent {
        if order > 1 {
            // Lift the accumulated rational terms from Q^(order-2) to Q^(order-1).
            common_denominator = common_denominator.try_mul(&quadratic.quadratic)?;
            limits.check_bits(common_denominator.coefficient_bits())?;
            rational_numerator = rational_numerator.try_mul(&quadratic.quadratic)?;
            let previous_order = order - 1;
            let denominator_coefficient =
                BigRational::from_integer(BigInt::from(2 * previous_order))
                    * &quadratic.radius_squared;
            let rational_coefficient = BigRational::one() / &denominator_coefficient;
            let recurrence_coefficient =
                BigRational::from_integer(BigInt::from(2 * order - 3)) / &denominator_coefficient;
            check_coefficient(&rational_coefficient, limits)?;
            check_coefficient(&recurrence_coefficient, limits)?;

            integral_power_rational_numerator = quadratic
                .quadratic
                .try_mul(&integral_power_rational_numerator)?
                .scale(&recurrence_coefficient)
                .add(&quadratic.centered_variable.scale(&rational_coefficient));
            limits.check_bits(integral_power_rational_numerator.coefficient_bits())?;
            integral_power_arctan *= recurrence_coefficient;
        }

        let centered_coefficient = coefficients[2 * (order - 1)].clone();
        let constant_coefficient = coefficients[2 * (order - 1) + 1].clone();
        check_coefficient(&centered_coefficient, limits)?;
        check_coefficient(&constant_coefficient, limits)?;
        if !centered_coefficient.is_zero() {
            if order == 1 {
                logarithmic_terms.push(LogAbsTerm {
                    coefficient: centered_coefficient / BigRational::from_integer(BigInt::from(2)),
                    argument: denominator.clone(),
                    positive_argument: true,
                });
            } else {
                let divisor = BigRational::from_integer(BigInt::from(2 * (order - 1)));
                let rational_coefficient = -centered_coefficient / divisor;
                check_coefficient(&rational_coefficient, limits)?;
                rational_numerator += UniPolynomial::constant(rational_coefficient);
            }
        }
        if !constant_coefficient.is_zero() {
            rational_numerator += integral_power_rational_numerator.scale(&constant_coefficient);
            arctan_coefficient += constant_coefficient * &integral_power_arctan;
            check_coefficient(&arctan_coefficient, limits)?;
        }
        limits.check_bits(rational_numerator.coefficient_bits())?;
    }

    let polynomial_part = dense_from_polynomial(&rational_part.to_polynomial()?, variable, limits)?;
    rational_numerator = rational_numerator.add(&common_denominator.try_mul(&polynomial_part)?);
    limits.check_bits(rational_numerator.coefficient_bits())?;
    *rational_part = rational_numerator.to_rational_function(&common_denominator, variable)?;

    if !arctan_coefficient.is_zero() {
        arctangent_terms.push(ArcTanTerm {
            coefficient: Expr::mul([
                Expr::from_normalized_rational(arctan_coefficient.clone()),
                inverse_quadratic_radius_expr(&quadratic.radius_squared)?,
            ]),
            rational_scale: arctan_coefficient,
            centered_variable: centered,
            radius: quadratic_radius_expr(&quadratic.radius_squared)?,
            radius_squared: quadratic.radius_squared.clone(),
            quadratic: denominator,
        });
    }
    Ok(())
}

fn insert_nonzero_requirement(requirements: &mut Vec<Polynomial>, polynomial: Polynomial) {
    if polynomial_has_positive_degree(&polynomial) && !requirements.contains(&polynomial) {
        requirements.push(polynomial);
    }
}

pub(super) fn check_rational_function_coefficients(
    function: &RationalFunction,
    limits: RationalIntegrationLimits,
) -> Result<(), IntegrationError> {
    for polynomial in [function.numerator(), function.denominator()] {
        for (_, coefficient) in polynomial.terms() {
            check_coefficient(coefficient, limits)?;
        }
    }
    Ok(())
}

pub(super) fn polynomial_has_positive_degree(polynomial: &Polynomial) -> bool {
    polynomial
        .terms()
        .any(|(exponents, _)| exponents.iter().any(|exponent| *exponent > 0))
}

pub(super) fn derivative_polynomial(
    polynomial: &Polynomial,
    variable: &Symbol,
) -> Result<Polynomial, IntegrationError> {
    let dense = dense_from_polynomial(polynomial, variable, RationalIntegrationLimits::default())?;
    Ok(dense.derivative().to_polynomial(variable))
}

pub(super) fn differentiate_rational_function(
    function: &RationalFunction,
    variable: &Symbol,
) -> Result<RationalFunction, IntegrationError> {
    let numerator_derivative =
        RationalFunction::from_polynomial(derivative_polynomial(function.numerator(), variable)?);
    let denominator_derivative =
        RationalFunction::from_polynomial(derivative_polynomial(function.denominator(), variable)?);
    let numerator = numerator_derivative
        .mul(&RationalFunction::from_polynomial(
            function.denominator().clone(),
        ))?
        .sub(
            &RationalFunction::from_polynomial(function.numerator().clone())
                .mul(&denominator_derivative)?,
        )?;
    let denominator = RationalFunction::from_polynomial(function.denominator().clone()).pow(2)?;
    Ok(numerator.div(&denominator)?)
}
