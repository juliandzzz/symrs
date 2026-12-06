//! Exact Lax, soliton, Painleve, and conservation-law workflows for integrable PDEs.

use std::cell::RefCell;

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use symrs::Expr;
use symrs_continuum::integrable_pde::IntegrableError;

use crate::coerce;
use crate::core::PyExpr;
use crate::support::symrs_error;

type Derivation<'a> = &'a dyn Fn(&Expr) -> Result<Expr, IntegrableError>;

mod jet;
mod magri;
mod painleve;
mod solitons;
mod zero_curvature;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    jet::register(module)?;
    zero_curvature::register(module)?;
    magri::register(module)?;
    solitons::register(module)?;
    painleve::register(module)
}

/// Runs an operation whose derivation must remain `IntegrableError`-valued.
pub(super) fn with_derivation<T>(
    callback: &Bound<'_, PyAny>,
    operation: impl FnOnce(Derivation<'_>) -> Result<T, IntegrableError>,
) -> PyResult<T> {
    require_callable(callback)?;
    let failure = RefCell::new(None);
    let result = operation(&native_derivation(callback, &failure));
    finish_derivation(result, failure)
}

/// Runs an operation with separate Python spatial and temporal derivations.
pub(super) fn with_derivations<T>(
    dx: &Bound<'_, PyAny>,
    dt: &Bound<'_, PyAny>,
    operation: impl FnOnce(Derivation<'_>, Derivation<'_>) -> Result<T, IntegrableError>,
) -> PyResult<T> {
    require_callable(dx)?;
    require_callable(dt)?;
    let failure = RefCell::new(None);
    let result = operation(
        &native_derivation(dx, &failure),
        &native_derivation(dt, &failure),
    );
    finish_derivation(result, failure)
}

pub(super) fn call_derivation(callback: &Bound<'_, PyAny>, expression: &Expr) -> PyResult<Expr> {
    let argument = PyExpr::from_expr(expression.clone());
    coerce::expr(&callback.call1((argument,))?)
}

fn require_callable(callback: &Bound<'_, PyAny>) -> PyResult<()> {
    if callback.is_callable() {
        Ok(())
    } else {
        Err(PyTypeError::new_err("derivative must be callable"))
    }
}

fn native_derivation<'a>(
    callback: &'a Bound<'_, PyAny>,
    failure: &'a RefCell<Option<PyErr>>,
) -> impl Fn(&Expr) -> Result<Expr, IntegrableError> + 'a {
    move |expression| {
        call_derivation(callback, expression).map_err(|error| {
            failure.replace(Some(error));
            // The native API requires IntegrableError. Stop the operation and
            // restore the original Python exception at the boundary.
            IntegrableError::JetOrderOverflow
        })
    }
}

fn finish_derivation<T>(
    result: Result<T, IntegrableError>,
    failure: RefCell<Option<PyErr>>,
) -> PyResult<T> {
    match failure.into_inner() {
        Some(error) => Err(error),
        None => result.map_err(symrs_error),
    }
}
