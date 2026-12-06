//! Python bindings for computational algebraic number theory (`symrs.ant`).

use crate::coerce::fraction;
use num_rational::BigRational;
use pyo3::Borrowed;
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use symrs_ant::AntError;
use symrs_ant::elliptic::RationalPoint;

use crate::core::PyExpr;

mod class_field;
mod diophantine;
mod elliptic;
mod elliptic_reports;
mod galois;
mod kedlaya;
mod modular;
mod number_field;
mod padic;
mod symbols;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    number_field::register(module)?;
    padic::register(module)?;
    galois::register(module)?;
    elliptic::register(module)?;
    elliptic_reports::register(module)?;
    modular::register(module)?;
    symbols::register(module)?;
    class_field::register(module)?;
    kedlaya::register(module)?;
    diophantine::register(module)
}

struct Rational(BigRational);

type AffinePoint = (Py<PyAny>, Py<PyAny>);
type Point = Option<AffinePoint>;

fn output_point(py: Python<'_>, point: &RationalPoint) -> PyResult<Point> {
    match point {
        RationalPoint::Infinity => Ok(None),
        RationalPoint::Affine { .. } => output_affine_point(py, point).map(Some),
    }
}

fn output_affine_point(py: Python<'_>, point: &RationalPoint) -> PyResult<AffinePoint> {
    let RationalPoint::Affine { x, y } = point else {
        unreachable!("basis points are affine")
    };
    Ok((fraction(py, x)?, fraction(py, y)?))
}

impl<'a, 'py> FromPyObject<'a, 'py> for Rational {
    type Error = PyErr;

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        PyExpr::coerce_rational(&value).map(Self)
    }
}

fn ant_error(error: AntError) -> PyErr {
    let message = error.to_string();
    match error {
        AntError::Unsupported(_) => PyNotImplementedError::new_err(message),
        AntError::ResourceLimit(_) | AntError::Arithmetic(_) | AntError::Numeric(_) => {
            PyRuntimeError::new_err(message)
        }
        AntError::InvalidInput(_) | AntError::NotPrime(_) => PyValueError::new_err(message),
    }
}

fn polynomial_latex(coefficients: &[BigRational], variable: &str) -> String {
    use std::fmt::Write;

    use num_traits::{One, Signed, Zero};

    let mut output = String::new();
    for (power, coefficient) in coefficients.iter().enumerate().rev() {
        if coefficient.is_zero() {
            continue;
        }
        if coefficient.is_negative() {
            output.push('-');
        } else if !output.is_empty() {
            output.push('+');
        }
        let magnitude = coefficient.abs();
        if power == 0 || !magnitude.is_one() {
            output.push_str(&rational_latex(&magnitude));
        }
        if power != 0 {
            output.push_str(variable);
        }
        if power > 1 {
            write!(output, "^{{{power}}}").unwrap();
        }
    }
    if output.is_empty() {
        "0".into()
    } else {
        output
    }
}

fn rational_latex(value: &BigRational) -> String {
    if value.is_integer() {
        value.numer().to_string()
    } else {
        format!(r"\frac{{{}}}{{{}}}", value.numer(), value.denom())
    }
}
