//! Shared helpers: error conversion, exact-value coercion, and simplification.

pub(crate) mod cancel;
mod errors;
mod limits;

pub(crate) use errors::{PyErrorMapping, symrs_error};
pub(crate) use limits::py_limits;

use std::borrow::Borrow;
use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use pyo3::exceptions::{PyAttributeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyInt};
pub(crate) use symrs::math::simplify::simplify_expression;
use symrs::{Expr, Symbol};

pub(crate) fn type_error(value: &Bound<'_, PyAny>, expected: &str) -> PyErr {
    let actual = value
        .get_type()
        .name()
        .map(|name| name.to_string())
        .unwrap_or_else(|_| "unknown".to_owned());
    PyTypeError::new_err(format!("expected {expected}, got {actual}"))
}

pub(crate) fn fraction(py: Python<'_>, value: &BigRational) -> PyResult<Py<PyAny>> {
    let constructor = py.import("fractions")?.getattr("Fraction")?;
    make_fraction(&constructor, value)
}

pub(crate) fn fractions(
    py: Python<'_>,
    values: impl IntoIterator<Item = impl Borrow<BigRational>>,
) -> PyResult<Vec<Py<PyAny>>> {
    let constructor = py.import("fractions")?.getattr("Fraction")?;
    values
        .into_iter()
        .map(|value| make_fraction(&constructor, value.borrow()))
        .collect()
}

fn make_fraction(constructor: &Bound<'_, PyAny>, value: &BigRational) -> PyResult<Py<PyAny>> {
    Ok(constructor.call1((value.numer(), value.denom()))?.unbind())
}

pub(crate) fn try_rational(value: &Bound<'_, PyAny>) -> PyResult<Option<BigRational>> {
    if let Ok(integer) = value.extract::<BigInt>() {
        return Ok(Some(BigRational::from_integer(integer)));
    }
    rational_value(value)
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

pub(crate) fn default_precision() -> symrs::math::BinaryPrecision {
    symrs::math::BinaryPrecision::new(200).expect("200 is a valid binary precision")
}

pub(crate) fn expression_power(base: Expr, exponent: Expr) -> PyResult<Expr> {
    if let Some(value) = exponent.as_rational() {
        return Ok(Expr::pow_rational(base, value.clone())
            .map_err(symrs_error)?
            .with_conditions(exponent.domain_conditions().iter().cloned()));
    }
    Ok(symrs::math::real_power(base, exponent))
}

pub(crate) fn rational_power(base: &Expr, exponent: &BigRational) -> PyResult<Expr> {
    Expr::pow_rational(base.clone(), exponent.clone()).map_err(symrs_error)
}

pub(crate) fn integer_power(base: &Expr, exponent: &BigInt) -> PyResult<Expr> {
    Expr::pow(base.clone(), exponent.clone()).map_err(symrs_error)
}

/// Builds exact fixed-point bindings keyed by symbol name.
pub(crate) fn exact_bindings(
    environment: &Bound<'_, PyDict>,
    precision: symrs::math::BinaryPrecision,
) -> PyResult<BTreeMap<Symbol, symrs::math::HighPrecisionReal>> {
    let mut result = BTreeMap::new();
    for (key, value) in environment.iter() {
        let name: String = key
            .extract()
            .map_err(|_| PyTypeError::new_err("compiled evaluator keys must be symbol names"))?;
        let high_precision = if value.is_instance_of::<PyInt>() {
            let integer: BigInt = value.extract()?;
            symrs::math::HighPrecisionReal::from_integer(&integer, precision)
                .map_err(symrs_error)?
        } else {
            let float: f64 = value.extract()?;
            symrs::math::HighPrecisionReal::from_f64(float, precision).map_err(symrs_error)?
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
