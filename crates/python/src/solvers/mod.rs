//! Exact and numerical equation, inequality, and optimization solvers.

mod advanced;
mod differential_equation;
mod diophantine;
mod domain;
mod higher_order_ode;
mod inequalities;
mod linear_program;

mod logic;
pub(crate) use logic::PyBoolExpr;
mod numeric_root;
mod ode_pde;
mod recurrence;
pub(crate) mod roots;
pub(crate) mod solve;
mod transcendental;

use num_traits::Zero;
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyModule};
use symrs::{DomainCondition, Expr};

use crate::core::PyExpr;
use crate::support::type_error;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    differential_equation::register(module)?;
    diophantine::register(module)?;
    domain::register(module)?;
    higher_order_ode::register(module)?;
    inequalities::register(module)?;
    linear_program::register(module)?;
    logic::register(module)?;
    numeric_root::register(module)?;
    ode_pde::register(module)?;
    recurrence::register(module)?;
    roots::register(module)?;
    module.add_function(wrap_pyfunction!(solve::solve_polynomial, module)?)?;
    module.add_function(wrap_pyfunction!(solve::linsolve, module)?)?;
    transcendental::register(module)?;
    advanced::register(module)
}

/// Normalizes an exact expression or public Eq to an expression equal to zero.
fn coerce_equation(value: &Bound<'_, PyAny>) -> PyResult<Expr> {
    try_coerce_equation(value)?
        .ok_or_else(|| type_error(value, "symrs.Eq, symrs.Expr, int, or fractions.Fraction"))
}

fn try_coerce_equation(value: &Bound<'_, PyAny>) -> PyResult<Option<Expr>> {
    if let Some(expression) = PyExpr::try_coerce_expr(value)? {
        return Ok(Some(expression));
    }
    let eq_type = PyModule::import(value.py(), "symrs.formula")?.getattr("Eq")?;
    if value.get_type().is(&eq_type) {
        let expression = value.call_method0("as_expr")?;
        return Ok(Some(expression.cast::<PyExpr>()?.borrow().inner.clone()));
    }
    Ok(None)
}

fn coerce_coefficients(values: &Bound<'_, PyAny>) -> PyResult<Vec<Expr>> {
    values
        .try_iter()?
        .map(|value| PyExpr::coerce_expr(&value?))
        .collect()
}

fn zero_value(expression: &Expr) -> bool {
    expression.as_rational().is_some_and(Zero::is_zero)
}

fn format_condition(condition: &DomainCondition) -> String {
    match condition {
        DomainCondition::NonZero(expr) => format!("{expr} != 0"),
        DomainCondition::Predicate { name, args } => {
            let arguments = args
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            format!("{name}({arguments})")
        }
    }
}
