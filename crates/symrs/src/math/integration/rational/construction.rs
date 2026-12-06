use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::{Expr, Polynomial, RationalFunction, Symbol};

use super::dense_poly::*;
use super::partial_fractions::LinearFactor;
use super::quadratic::{
    AlgebraicQuadraticPair, QuadraticPartialFraction, QuadraticPower,
    inverse_quadratic_radius_expr, quadratic_radius_expr,
};
use super::{
    ArcTanTerm, IntegrationError, LogAbsTerm, RationalIntegral, RationalIntegrationLimits,
};

pub(super) enum IntegrationTerms<'a> {
    PolynomialOnly,
    Linear {
        factors: &'a [LinearFactor],
        coefficients: &'a [BigRational],
    },
    LogarithmicDerivative {
        coefficient: BigRational,
        argument: UniPoly,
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
    polynomial_part: &UniPoly,
    terms: IntegrationTerms<'_>,
    function: &RationalFunction,
    variable: &Symbol,
    limits: RationalIntegrationLimits,
) -> Result<RationalIntegral, IntegrationError> {
    let mut integrated = vec![BigRational::zero(); polynomial_part.coefficients.len() + 1];
    for (degree, coefficient) in polynomial_part.coefficients.iter().enumerate() {
        integrated[degree + 1] = coefficient / BigRational::from_integer(BigInt::from(degree + 1));
    }
    let mut rational_part = RationalFunction::from_polynomial(polynomial_from_dense(
        &UniPoly::new(integrated),
        variable,
    ));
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
        && !positive_quadratic
            .is_some_and(|evidence| evidence.proves_denominator(function.denominator(), variable))
        && !algebraic_quadratic_pair
            .is_some_and(|evidence| evidence.proves_denominator(function.denominator(), variable))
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
                let argument = polynomial_from_dense(&argument, variable);
                insert_nonzero_requirement(&mut domain_requirements, argument.clone());
                logarithmic_terms.push(LogAbsTerm {
                    coefficient,
                    argument,
                    positive_argument: false,
                });
            }
        }
        IntegrationTerms::Linear {
            factors,
            coefficients,
        } => {
            if coefficients.len()
                != factors
                    .iter()
                    .map(|factor| factor.multiplicity)
                    .sum::<usize>()
            {
                return Err(IntegrationError::PartialFractionFailure);
            }
            let mut index = 0;
            for factor in factors {
                let linear = UniPoly::new(vec![-factor.root.clone(), BigRational::one()]);
                for order in 1..=factor.multiplicity {
                    let coefficient = coefficients[index].clone();
                    index += 1;
                    if coefficient.is_zero() {
                        continue;
                    }
                    if order == 1 {
                        let argument = polynomial_from_dense(&linear, variable);
                        insert_nonzero_requirement(&mut domain_requirements, argument.clone());
                        logarithmic_terms.push(LogAbsTerm {
                            coefficient,
                            argument,
                            positive_argument: false,
                        });
                    } else {
                        let denominator = linear.pow(order - 1)?;
                        let divisor =
                            BigRational::from_integer(BigInt::from(1) - BigInt::from(order));
                        let constant = UniPoly::new(vec![coefficient / divisor]);
                        let term = rational_function_from_dense(&constant, &denominator, variable)?;
                        rational_part = rational_part.add(&term)?;
                    }
                }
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
    if coefficients.len() != 2 * quadratic.exponent {
        return Err(IntegrationError::PartialFractionFailure);
    }
    let centered = polynomial_from_dense(&quadratic.centered_variable, variable);
    let denominator = polynomial_from_dense(&quadratic.quadratic, variable);
    let mut powers = Vec::with_capacity(quadratic.exponent);
    let mut q_power = UniPoly::one();
    for power in 0..quadratic.exponent {
        if power > 0 {
            q_power = q_power.mul(&quadratic.quadratic)?;
            check_dense_coefficients(&q_power, limits)?;
        }
        powers.push(q_power.clone());
    }
    let common_denominator = powers
        .last()
        .cloned()
        .ok_or(IntegrationError::PartialFractionFailure)?;
    let mut rational_numerator = UniPoly::zero();
    let mut integral_power_rational_numerator = UniPoly::zero();
    let mut integral_power_arctan = BigRational::one();
    let mut arctan_coefficient = BigRational::zero();

    for order in 1..=quadratic.exponent {
        if order > 1 {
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
                .mul(&integral_power_rational_numerator)?
                .scale(&recurrence_coefficient)
                .add(&quadratic.centered_variable.scale(&rational_coefficient));
            check_dense_coefficients(&integral_power_rational_numerator, limits)?;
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
                let power = quadratic.exponent - order;
                rational_numerator =
                    rational_numerator.add(&powers[power].scale(&rational_coefficient));
            }
        }
        if !constant_coefficient.is_zero() {
            let power = quadratic.exponent - order;
            let scaled_rational = integral_power_rational_numerator
                .mul(&powers[power])?
                .scale(&constant_coefficient);
            rational_numerator = rational_numerator.add(&scaled_rational);
            arctan_coefficient += constant_coefficient * &integral_power_arctan;
            check_coefficient(&arctan_coefficient, limits)?;
        }
    }

    let polynomial_part = dense_from_polynomial(&rational_part.to_polynomial()?, variable, limits)?;
    rational_numerator = rational_numerator.add(&common_denominator.mul(&polynomial_part)?);
    check_dense_coefficients(&rational_numerator, limits)?;
    *rational_part =
        rational_function_from_dense(&rational_numerator, &common_denominator, variable)?;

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

fn check_rational_function_coefficients(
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
    Ok(polynomial_from_dense(&dense.derivative(), variable))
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
