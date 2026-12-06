use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::math::{
    RationalFunctionMatrix, RationalFunctionMatrixError, RealAlgebraic, RealAlgebraicError,
    RealAlgebraicLimits, RealAlgebraicResource, real_roots_with_limits,
};
use crate::{RationalFunction, Symbol};

use super::dense_poly::*;
use super::quadratic::QuadraticPower;
use super::{IntegrationError, IntegrationResource, RationalIntegrationLimits};

#[derive(Clone, Debug)]
pub(super) struct LinearFactor {
    pub(super) root: BigRational,
    pub(super) multiplicity: usize,
}

pub(super) fn factor_rational_linear_denominator(
    denominator: &UniPoly,
    variable: &Symbol,
    limits: RationalIntegrationLimits,
) -> Result<Vec<LinearFactor>, IntegrationError> {
    let degree = denominator
        .degree()
        .ok_or(IntegrationError::UnsupportedDenominator)?;
    if degree == 0 {
        return Ok(Vec::new());
    }
    if degree > limits.max_partial_fraction_dimension {
        return Err(resource_limit(
            IntegrationResource::PartialFractionDimension,
            limits.max_partial_fraction_dimension as u64,
        ));
    }
    let primitive = primitive_integer_coefficients(denominator, limits)?;
    let denominator_bound = primitive
        .last()
        .map(|coefficient| coefficient.abs())
        .filter(|coefficient| !coefficient.is_zero())
        .ok_or(IntegrationError::UnsupportedDenominator)?;
    let polynomial = polynomial_from_dense(denominator, variable);
    let root_limits = RealAlgebraicLimits {
        max_degree: limits.max_degree,
        max_coefficient_bits: limits.max_coefficient_bits,
        max_refinements: limits.max_root_refinements,
        ..RealAlgebraicLimits::default()
    };
    let mut roots = real_roots_with_limits(&polynomial, root_limits).map_err(map_root_error)?;
    let mut rational_roots = Vec::new();
    for root in &mut roots {
        if let Some(value) =
            rational_root_in_interval(root, &denominator_bound, denominator, root_limits, limits)?
        {
            rational_roots.push(value);
        }
    }
    rational_roots.sort();
    rational_roots.dedup();

    let mut remainder = denominator.clone();
    let mut factors = Vec::with_capacity(rational_roots.len());
    for root in rational_roots {
        let mut multiplicity = 0;
        while let Some(quotient) = remainder.divide_linear(&root) {
            remainder = quotient;
            multiplicity += 1;
        }
        if multiplicity > 0 {
            factors.push(LinearFactor { root, multiplicity });
        }
    }
    if remainder.degree().is_some_and(|degree| degree > 0) {
        return Err(IntegrationError::UnsupportedDenominator);
    }
    Ok(factors)
}

fn primitive_integer_coefficients(
    polynomial: &UniPoly,
    limits: RationalIntegrationLimits,
) -> Result<Vec<BigInt>, IntegrationError> {
    let mut common_denominator = BigInt::one();
    for coefficient in &polynomial.coefficients {
        let denominator = coefficient.denom();
        let divisor = bigint_gcd(common_denominator.clone(), denominator.clone());
        common_denominator = (common_denominator / divisor) * denominator;
    }
    let mut integers = polynomial
        .coefficients
        .iter()
        .map(|coefficient| coefficient.numer() * (&common_denominator / coefficient.denom()))
        .collect::<Vec<_>>();
    let content = integers
        .iter()
        .fold(BigInt::zero(), |gcd, value| bigint_gcd(gcd, value.abs()));
    if content.is_zero() {
        return Err(IntegrationError::UnsupportedDenominator);
    }
    for coefficient in &mut integers {
        *coefficient /= &content;
    }
    if integers
        .last()
        .is_some_and(|coefficient| coefficient.is_negative())
    {
        for coefficient in &mut integers {
            *coefficient = -coefficient.clone();
        }
    }
    for coefficient in &integers {
        if coefficient.bits() > limits.max_coefficient_bits {
            return Err(resource_limit(
                IntegrationResource::CoefficientBits,
                limits.max_coefficient_bits,
            ));
        }
    }
    Ok(integers)
}

fn bigint_gcd(mut left: BigInt, mut right: BigInt) -> BigInt {
    left = left.abs();
    right = right.abs();
    while !right.is_zero() {
        let remainder = &left % &right;
        left = right;
        right = remainder;
    }
    left
}

fn rational_root_in_interval(
    root: &mut RealAlgebraic,
    denominator_bound: &BigInt,
    polynomial: &UniPoly,
    root_limits: RealAlgebraicLimits,
    limits: RationalIntegrationLimits,
) -> Result<Option<BigRational>, IntegrationError> {
    let required_width = BigRational::new(BigInt::one(), denominator_bound * denominator_bound);
    let mut refinements = 0;
    while root.isolating_interval().upper() - root.isolating_interval().lower() >= required_width {
        if refinements >= limits.max_root_refinements {
            return Err(resource_limit(
                IntegrationResource::RootRefinements,
                limits.max_root_refinements as u64,
            ));
        }
        root.refine_with_limits(root_limits)
            .map_err(map_root_error)?;
        refinements += 1;
    }
    let interval = root.isolating_interval();
    let midpoint =
        (interval.lower() + interval.upper()) / BigRational::from_integer(BigInt::from(2));
    let candidate = nearest_rational_with_denominator_bound(&midpoint, denominator_bound);
    if interval.contains(&candidate) && polynomial.evaluate(&candidate).is_zero() {
        check_coefficient(&candidate, limits)?;
        Ok(Some(candidate))
    } else {
        Ok(None)
    }
}

fn nearest_rational_with_denominator_bound(
    value: &BigRational,
    max_denominator: &BigInt,
) -> BigRational {
    let negative = value.is_negative();
    let positive = value.abs();
    let mut numerator = positive.numer().clone();
    let mut denominator = positive.denom().clone();
    let mut p0 = BigInt::zero();
    let mut p1 = BigInt::one();
    let mut q0 = BigInt::one();
    let mut q1 = BigInt::zero();

    loop {
        let partial = &numerator / &denominator;
        let q2 = &q0 + &partial * &q1;
        if q2 > *max_denominator {
            break;
        }
        let p2 = &p0 + &partial * &p1;
        p0 = p1;
        p1 = p2;
        q0 = q1;
        q1 = q2;
        let remainder = numerator % &denominator;
        if remainder.is_zero() {
            let exact = BigRational::new(p1, q1);
            return if negative { -exact } else { exact };
        }
        numerator = denominator;
        denominator = remainder;
    }

    let multiplier = (max_denominator - &q0) / &q1;
    let semi_numerator = &p0 + &multiplier * &p1;
    let semi_denominator = &q0 + &multiplier * &q1;
    let convergent = BigRational::new(p1, q1);
    let semiconvergent = BigRational::new(semi_numerator, semi_denominator);
    let nearest = if (&positive - &convergent).abs() <= (&positive - &semiconvergent).abs() {
        convergent
    } else {
        semiconvergent
    };
    if negative { -nearest } else { nearest }
}

fn map_root_error(error: RealAlgebraicError) -> IntegrationError {
    match error {
        RealAlgebraicError::ResourceLimit { resource, limit } => {
            let resource = match resource {
                RealAlgebraicResource::Degree => IntegrationResource::Degree,
                RealAlgebraicResource::CoefficientBits => IntegrationResource::CoefficientBits,
                RealAlgebraicResource::Refinements => IntegrationResource::RootRefinements,
                RealAlgebraicResource::PolynomialSteps | RealAlgebraicResource::RootIntervals => {
                    IntegrationResource::RootIsolationWork
                }
            };
            resource_limit(resource, limit)
        }
        error => IntegrationError::RealAlgebraic(error),
    }
}

#[derive(Clone, Debug)]
pub(super) struct PartialFractionSystem {
    matrix: RationalFunctionMatrix,
    right_hand_side: RationalFunctionMatrix,
    dimension: usize,
}

pub(super) fn build_partial_fraction_system(
    proper_part: &UniPoly,
    denominator: &UniPoly,
    factors: &[LinearFactor],
    limits: RationalIntegrationLimits,
) -> Result<PartialFractionSystem, IntegrationError> {
    let dimension = denominator
        .degree()
        .ok_or(IntegrationError::UnsupportedDenominator)?;
    if dimension > limits.max_partial_fraction_dimension {
        return Err(resource_limit(
            IntegrationResource::PartialFractionDimension,
            limits.max_partial_fraction_dimension as u64,
        ));
    }
    let mut basis = Vec::with_capacity(dimension);
    for factor in factors {
        let linear = UniPoly::new(vec![-factor.root.clone(), BigRational::one()]);
        for order in 1..=factor.multiplicity {
            let divisor = linear.pow(order)?;
            basis.push(denominator.exact_div(&divisor)?);
        }
    }
    if basis.len() != dimension {
        return Err(IntegrationError::UnsupportedDenominator);
    }
    let rows = (0..dimension)
        .map(|degree| {
            basis
                .iter()
                .map(|polynomial| {
                    let coefficient = polynomial.coefficient(degree);
                    check_coefficient(&coefficient, limits)?;
                    Ok(RationalFunction::from_rational(coefficient))
                })
                .collect::<Result<Vec<_>, IntegrationError>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let rhs_rows = (0..dimension)
        .map(|degree| {
            let coefficient = proper_part.coefficient(degree);
            check_coefficient(&coefficient, limits)?;
            Ok(vec![RationalFunction::from_rational(coefficient)])
        })
        .collect::<Result<Vec<_>, IntegrationError>>()?;
    Ok(PartialFractionSystem {
        matrix: RationalFunctionMatrix::from_rows(rows)?,
        right_hand_side: RationalFunctionMatrix::from_rows(rhs_rows)?,
        dimension,
    })
}

pub(super) fn solve_quadratic_partial_fractions(
    proper_part: &UniPoly,
    quadratic: &QuadraticPower,
    limits: RationalIntegrationLimits,
) -> Result<Vec<BigRational>, IntegrationError> {
    let dimension = quadratic
        .exponent
        .checked_mul(2)
        .ok_or_else(|| resource_limit(IntegrationResource::PartialFractionDimension, u64::MAX))?;
    if dimension > limits.max_partial_fraction_dimension {
        return Err(resource_limit(
            IntegrationResource::PartialFractionDimension,
            limits.max_partial_fraction_dimension as u64,
        ));
    }
    let center = quadratic.centered_variable.coefficient(0);
    let mut residual = proper_part.clone();
    let mut coefficients = vec![BigRational::zero(); dimension];
    for order in (1..=quadratic.exponent).rev() {
        let (quotient, remainder) = residual.div_rem(&quadratic.quadratic)?;
        if remainder.degree().is_some_and(|degree| degree > 1) {
            return Err(IntegrationError::PartialFractionFailure);
        }
        let centered_coefficient = remainder.coefficient(1);
        let constant_coefficient = remainder.coefficient(0) - &centered_coefficient * &center;
        check_coefficient(&centered_coefficient, limits)?;
        check_coefficient(&constant_coefficient, limits)?;
        coefficients[2 * (order - 1)] = centered_coefficient;
        coefficients[2 * (order - 1) + 1] = constant_coefficient;
        residual = quotient;
        check_dense_coefficients(&residual, limits)?;
    }
    if !residual.is_zero() {
        return Err(IntegrationError::PartialFractionFailure);
    }
    Ok(coefficients)
}

pub(super) fn solve_partial_fraction_system(
    system: &PartialFractionSystem,
    limits: RationalIntegrationLimits,
) -> Result<Vec<BigRational>, IntegrationError> {
    let solution = match system.matrix.solve(&system.right_hand_side) {
        Ok(solution) => solution,
        Err(RationalFunctionMatrixError::Singular) => {
            return Err(IntegrationError::PartialFractionFailure);
        }
        Err(error) => return Err(IntegrationError::Matrix(error)),
    };
    if solution.columns() != 1 || solution.rows() != system.dimension {
        return Err(IntegrationError::PartialFractionFailure);
    }
    solution
        .entries()
        .iter()
        .map(|entry| {
            let coefficient = entry
                .as_rational()
                .ok_or(IntegrationError::PartialFractionFailure)?;
            check_coefficient(&coefficient, limits)?;
            Ok(coefficient)
        })
        .collect()
}
