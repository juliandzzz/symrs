//! Generic distributive expansion for non-polynomial expressions.

use pyo3::prelude::*;
use symrs::{Expr, Polynomial, PolynomialError};

use crate::support::symrs_error;

/// Only non-polynomial expressions need generic distributive expansion.
pub(crate) fn expand_expression(expression: &Expr) -> PyResult<Expr> {
    match Polynomial::from_expr(expression) {
        Ok(polynomial) => Ok(polynomial.to_expr()),
        Err(PolynomialError::UnsupportedExpression(_) | PolynomialError::DomainRestricted) => {
            symrs::expand(expression).map_err(symrs_error)
        }
        Err(error) => Err(symrs_error(error)),
    }
}
