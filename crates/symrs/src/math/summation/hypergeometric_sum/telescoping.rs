use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::math::gosper::shift_rational_function;
use crate::math::matrix::RationalFunctionMatrix;
use crate::math::rational_function::{RationalFunction, RationalFunctionError};
use crate::math::univariate::{PolynomialConversionError, UniPolynomial, VariableMismatch};
use crate::{Expr, Polynomial, Symbol};

use super::evaluation::{
    check_evaluation_size, check_rational_bits, evaluate, function_is_regular, rational_power,
    summation_interval,
};
use super::{
    FiniteDifferenceCertificate, FiniteSumError, FiniteSumLimits, FiniteSumMethod, FiniteSumResult,
    SumRequest,
};

pub(super) fn polynomial_antidifference(
    polynomial: &Polynomial,
    variable: &Symbol,
    geometric_ratio: &BigRational,
    limits: &FiniteSumLimits,
) -> Result<Option<(RationalFunction, FiniteSumMethod)>, FiniteSumError> {
    let Some(degree) = UniPolynomial::sparse_degree(polynomial, variable)
        .map_err(|VariableMismatch(name)| FiniteSumError::OtherVariable(name))?
    else {
        return Ok(Some((
            RationalFunction::zero(),
            FiniteSumMethod::PowerSumPolynomial,
        )));
    };
    if geometric_ratio.is_one() {
        if degree <= crate::summation::MAX_POWER_SUM_DEGREE as usize {
            return Ok(Some((
                faulhaber_antidifference(polynomial, variable)?,
                FiniteSumMethod::PowerSumPolynomial,
            )));
        }
        return Ok(None);
    }
    if degree > limits.gosper.max_degree {
        return Ok(None);
    }
    let coefficients =
        match UniPolynomial::from_polynomial(polynomial, variable, limits.gosper.max_degree) {
            Ok(coefficients) => coefficients,
            Err(PolynomialConversionError::VariableMismatch(VariableMismatch(name))) => {
                return Err(FiniteSumError::OtherVariable(name));
            }
            Err(PolynomialConversionError::DegreeLimit { .. }) => return Ok(None),
        };
    let entries = (degree + 1).checked_mul(degree + 2);
    if coefficients.coefficient_bits() > limits.gosper.max_coefficient_bits
        || entries.is_none_or(|entries| entries > limits.gosper.max_linear_system_entries)
    {
        return Ok(None);
    }
    let mut columns = Vec::with_capacity(degree + 1);
    for power in 0..=degree {
        let basis = UniPolynomial::monomial(power, BigRational::one());
        columns.push(basis.shift(1).scale(geometric_ratio).sub(&basis));
    }
    let mut rows = vec![vec![RationalFunction::zero(); degree + 1]; degree + 1];
    for (row, entries) in rows.iter_mut().enumerate() {
        for (column, entry) in entries.iter_mut().enumerate() {
            *entry = RationalFunction::from_rational(columns[column].coefficient(row));
        }
    }
    let matrix = RationalFunctionMatrix::from_rows(rows)?;
    let rhs = RationalFunctionMatrix::new(
        degree + 1,
        1,
        (0..=degree)
            .map(|row| RationalFunction::from_rational(coefficients.coefficient(row)))
            .collect(),
    )?;
    let solution = matrix.solve(&rhs)?;
    let values = solution
        .entries()
        .iter()
        .map(|entry| {
            entry
                .as_rational()
                .ok_or(FiniteSumError::InvalidCertificate)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let antidifference = UniPolynomial::from_coefficients(values);
    if antidifference.coefficient_bits() > limits.gosper.max_coefficient_bits {
        return Ok(None);
    }
    let identity = antidifference
        .shift(1)
        .scale(geometric_ratio)
        .sub(&antidifference);
    if identity != coefficients {
        return Err(FiniteSumError::InvalidCertificate);
    }
    Ok(Some((
        RationalFunction::from_polynomial(antidifference.to_polynomial(variable)),
        FiniteSumMethod::PolynomialGeometric,
    )))
}

fn faulhaber_antidifference(
    polynomial: &Polynomial,
    variable: &Symbol,
) -> Result<RationalFunction, FiniteSumError> {
    let mut result = RationalFunction::zero();
    for (exponents, coefficient) in polynomial.terms() {
        let degree = exponents
            .iter()
            .enumerate()
            .filter(|(_, exponent)| **exponent != 0)
            .map(|(index, exponent)| {
                if polynomial.variables()[index] == *variable {
                    Ok(*exponent)
                } else {
                    Err(FiniteSumError::OtherVariable(
                        polynomial.variables()[index].name().to_owned(),
                    ))
                }
            })
            .collect::<Result<Vec<_>, _>>()?
            .first()
            .copied()
            .unwrap_or(0);
        let upper = Expr::symbol(variable.name());
        let faulhaber = crate::summation::power_sum_polynomial(degree, &upper)?;
        let faulhaber = Polynomial::from_expr(&faulhaber)?;
        let faulhaber = RationalFunction::from_polynomial(faulhaber);
        let previous_index =
            RationalFunction::variable(variable.clone()).sub(&RationalFunction::one())?;
        let shifted = faulhaber.substitute(&HashMap::from([(variable.clone(), previous_index)]))?;
        let term = shifted.mul(&RationalFunction::from_rational(coefficient.clone()))?;
        result = result.add(&term)?;
    }
    Ok(result)
}

pub(in crate::math::summation) fn hypergeometric_shift_quotient(
    rational_part: &RationalFunction,
    variable: &Symbol,
    geometric_ratio: &BigRational,
) -> Result<RationalFunction, RationalFunctionError> {
    let shifted = shift_rational_function(rational_part, variable, 1)?;
    let rational_ratio = shifted.div(rational_part)?;
    RationalFunction::from_rational(geometric_ratio.clone()).mul(&rational_ratio)
}

pub(super) fn try_telescope(
    request: &SumRequest<'_>,
    antidifference_coefficient: &RationalFunction,
    method: FiniteSumMethod,
) -> Result<Option<FiniteSumResult>, FiniteSumError> {
    let SumRequest {
        rational_part,
        geometric_ratio,
        variable,
        lower,
        upper,
        limits,
    } = *request;
    let shifted = shift_rational_function(antidifference_coefficient, variable, 1)?;
    let difference = RationalFunction::from_rational(geometric_ratio.clone())
        .mul(&shifted)?
        .sub(antidifference_coefficient)?;
    if difference != *rational_part {
        return Err(FiniteSumError::InvalidCertificate);
    }
    let Some((term_lower, term_upper, _)) = summation_interval(lower, upper) else {
        return Ok(Some(FiniteSumResult {
            value: BigRational::zero(),
            method: FiniteSumMethod::Empty,
            certificate: None,
        }));
    };
    let shifted_upper = upper + BigInt::one();
    let function_lower = lower.min(&shifted_upper).clone();
    let function_upper = lower.max(&shifted_upper).clone();
    check_evaluation_size(rational_part, &term_lower, limits)?;
    check_evaluation_size(rational_part, &term_upper, limits)?;
    check_evaluation_size(antidifference_coefficient, &function_lower, limits)?;
    check_evaluation_size(antidifference_coefficient, &function_upper, limits)?;
    if !function_is_regular(rational_part, variable, &term_lower, &term_upper, limits)? {
        return Ok(None);
    }
    match function_is_regular(
        antidifference_coefficient,
        variable,
        &function_lower,
        &function_upper,
        limits,
    ) {
        Ok(true) => {}
        Ok(false) | Err(FiniteSumError::PoleAt { .. }) => return Ok(None),
        Err(error) => return Err(error),
    }
    let upper_function_index = upper + BigInt::one();
    let upper_term = evaluate(antidifference_coefficient, variable, &upper_function_index)?
        * rational_power(geometric_ratio, &upper_function_index, limits)?;
    let lower_term = evaluate(antidifference_coefficient, variable, lower)?
        * rational_power(geometric_ratio, lower, limits)?;
    let value = upper_term - lower_term;
    check_rational_bits(&value, limits)?;
    let certificate = FiniteDifferenceCertificate::from_telescoped_sum(
        request,
        antidifference_coefficient,
        value.clone(),
    );
    if !certificate.verify_with_limits(limits) {
        return Err(FiniteSumError::InvalidCertificate);
    }
    Ok(Some(FiniteSumResult {
        value,
        method,
        certificate: Some(certificate),
    }))
}
