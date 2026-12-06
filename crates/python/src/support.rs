//! Shared helpers: error conversion, exact-value coercion, and simplification.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use pyo3::exceptions::{PyAttributeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyInt};
use symrs::{Assumptions, Expr, Symbol};

pub(crate) fn symrs_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

pub(crate) fn type_error(value: &Bound<'_, PyAny>, expected: &str) -> PyErr {
    let actual = value
        .get_type()
        .name()
        .map(|name| name.to_string())
        .unwrap_or_else(|_| "unknown".to_owned());
    PyTypeError::new_err(format!("expected {expected}, got {actual}"))
}

/// Extracts an exact rational from a Python `Fraction`-like object.
pub(crate) fn rational_value(value: &Bound<'_, PyAny>) -> PyResult<Option<BigRational>> {
    fn attribute<'py>(
        value: &Bound<'py, PyAny>,
        name: &str,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        match value.getattr(name) {
            Ok(value) => Ok(Some(value)),
            Err(error) if error.is_instance_of::<PyAttributeError>(value.py()) => Ok(None),
            Err(error) => Err(error),
        }
    }

    let Some(numerator) = attribute(value, "numerator")? else {
        return Ok(None);
    };
    let Some(denominator) = attribute(value, "denominator")? else {
        return Ok(None);
    };
    let Ok(numerator) = numerator.extract::<BigInt>() else {
        return Ok(None);
    };
    let Ok(denominator) = denominator.extract::<BigInt>() else {
        return Ok(None);
    };
    if denominator.is_zero() {
        return Err(PyValueError::new_err(
            "rational denominator must be nonzero",
        ));
    }
    Ok(Some(BigRational::new(numerator, denominator)))
}

pub(crate) fn default_precision() -> symrs::BinaryPrecision {
    symrs::BinaryPrecision::new(200).expect("200 is a valid binary precision")
}

pub(crate) fn rational_power(base: &Expr, exponent: &BigRational) -> PyResult<Expr> {
    Expr::pow_rational(base.clone(), exponent.clone()).map_err(symrs_error)
}

pub(crate) fn integer_power(base: &Expr, exponent: &BigInt) -> PyResult<Expr> {
    Expr::pow(base.clone(), exponent.clone()).map_err(symrs_error)
}

/// Applies elementary and rational canonical simplification.
pub(crate) fn simplify_expression(expression: &Expr, assumptions: &Assumptions) -> Expr {
    let elementary = symrs::simplify_elementary(expression).unwrap_or_else(|_| expression.clone());
    let combined = symrs::combine_fractional_powers(&elementary, Some(assumptions));
    let rational = match symrs::simplification::simplify(
        &combined,
        &[],
        symrs::simplification::SimplifyGoal::RationalCanonical,
        symrs::simplification::SimplifyLimits::default(),
    ) {
        Ok(result) => result.target().clone(),
        Err(_) => combined,
    };
    let powers = symrs::combine_fractional_powers(&rational, Some(assumptions));
    let combined_logs = symrs::logcombine(&powers, Some(assumptions));
    symrs::math::simplify_reciprocal_logs(&combined_logs, assumptions)
}

/// Builds exact fixed-point bindings keyed by symbol name.
pub(crate) fn exact_bindings(
    environment: &Bound<'_, PyDict>,
    precision: symrs::BinaryPrecision,
) -> PyResult<BTreeMap<Symbol, symrs::HighPrecisionReal>> {
    let mut result = BTreeMap::new();
    for (key, value) in environment.iter() {
        let name: String = key
            .extract()
            .map_err(|_| PyTypeError::new_err("compiled evaluator keys must be symbol names"))?;
        let high_precision = if value.is_instance_of::<PyInt>() {
            let integer: BigInt = value.extract()?;
            symrs::HighPrecisionReal::from_integer(&integer, precision).map_err(symrs_error)?
        } else {
            let float: f64 = value.extract()?;
            symrs::HighPrecisionReal::from_f64(float, precision).map_err(symrs_error)?
        };
        result.insert(Symbol::new(name), high_precision);
    }
    Ok(result)
}

/// Normalizes `**` exponent notation onto the kernel `^` operator.
pub(crate) fn normalize_powers(source: &str) -> String {
    source.replace("**", "^")
}

/// Parses the conservative kernel grammar, accepting both `^` and `**`.
pub(crate) fn parse_source(source: &str) -> PyResult<Expr> {
    symrs::parse_expr(&normalize_powers(source)).map_err(symrs_error)
}
