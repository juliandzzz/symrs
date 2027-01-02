//! Exact solving behind `Expr.solve`: rational equations, radical roots, and
//! certified real solutions.

use crate::core::PyExpr;
use crate::support::{PyErrorMapping, symrs_error};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyList, PyString};
use std::collections::HashMap;
use symrs::math::solving::equations::exact::{self, SolutionValue};
use symrs::{Expr, Symbol};

use super::roots::RealRoot;
use super::{coerce_equation, try_coerce_equation};

/// Solves expressions equal to zero or `Eq` objects for the declared variables,
/// normalizing singleton or iterable inputs. `vars` and the historical `variables`
/// keyword are aliases; passing both is an error. Over the default complex domain,
/// rational polynomial roots are exact even when there is no radical presentation.
///
/// Real-domain results are exact: structurally real radical expressions stay
/// expressions, and roots whose realness cannot be certified structurally fall
/// back to `RealRoot` certificates. Symbolic radical coefficients are rejected
/// for `domain=Reals` because their realness is branch-dependent. A real quadratic
/// graph can contain free coordinates guarded by the discriminant.
pub(crate) fn solve_python(
    py: Python<'_>,
    equations: &Bound<'_, PyAny>,
    vars: Option<&Bound<'_, PyAny>>,
    domain: Option<&Bound<'_, PyAny>>,
    variables: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let vars = match (vars, variables) {
        (Some(vars), None) | (None, Some(vars)) => vars,
        (None, None) => return Err(PyTypeError::new_err("solve requires vars")),
        (Some(_), Some(_)) => {
            return Err(PyTypeError::new_err(
                "pass either vars or variables, not both",
            ));
        }
    };
    let expressions = collect_equations(equations)?;
    let keys = collect_solve_keys(vars)?;
    let variables = keys
        .iter()
        .map(PyExpr::coerce_expr)
        .collect::<PyResult<Vec<_>>>()?;
    let keys: HashMap<_, _> = variables
        .iter()
        .map(|value| value.as_symbol().expect("validated solve key"))
        .zip(keys)
        .collect();
    let domain = super::domain::solve_domain(domain)?;
    let rows = py
        .detach(|| exact::solve_equations(&expressions, &variables, domain))
        .map_err(PyErrorMapping::into_py_err)?;
    let list = PyList::empty(py);
    for row in rows {
        let entry = PyDict::new(py);
        for (variable, value) in row {
            let value = solution_value_to_py(py, value)?;
            entry.set_item(&keys[&variable], value)?;
        }
        list.append(entry)?;
    }
    Ok(list.into_any().unbind())
}

fn solution_value_to_py(py: Python<'_>, value: SolutionValue) -> PyResult<Py<PyAny>> {
    match value {
        SolutionValue::Expression(expression) => {
            Ok(Py::new(py, PyExpr::from_expr(expression))?.into_any())
        }
        SolutionValue::Algebraic(root) => {
            Ok(Py::new(py, PyExpr::from_expr(root.to_expr()))?.into_any())
        }
        SolutionValue::Real(root) => Ok(Py::new(
            py,
            RealRoot {
                value: root,
                multiplicity: None,
            },
        )?
        .into_any()),
    }
}

fn collect_solve_keys<'py>(value: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let single = value.is_instance_of::<PyString>() || value.cast::<PyExpr>().is_ok();
    let values = if single {
        vec![value.clone()]
    } else {
        value.try_iter()?.collect::<PyResult<Vec<_>>>()?
    };
    values
        .into_iter()
        .map(|value| {
            let symbol = PyExpr::coerce_symbol(&value)?;
            if value.is_instance_of::<PyString>() {
                Ok(
                    Bound::new(value.py(), PyExpr::from_expr(Expr::symbol(symbol.name())))?
                        .into_any(),
                )
            } else {
                Ok(value)
            }
        })
        .collect()
}

/// Solves a zero-dimensional polynomial system over Q.
#[pyfunction]
pub(crate) fn solve_polynomial<'py>(
    py: Python<'py>,
    equations: &Bound<'py, PyAny>,
    variables: &Bound<'py, PyAny>,
) -> PyResult<Py<PyAny>> {
    let expressions = equations
        .try_iter()?
        .map(|equation| coerce_equation(&equation?))
        .collect::<PyResult<Vec<_>>>()?;
    let mut declared = Vec::new();
    for variable in variables.try_iter()? {
        symrs::check_cancelled().map_err(symrs_error)?;
        declared.push(PyExpr::coerce_symbol(&variable?)?);
    }
    let solutions = py
        .detach(|| exact::solve_polynomial_equations(&expressions, &declared))
        .map_err(PyErrorMapping::into_py_err)?;
    let rows = PyList::empty(py);
    for solution in solutions.solutions() {
        let row = PyDict::new(py);
        for (symbol, value) in declared.iter().zip(solution) {
            row.set_item(
                PyExpr::from_expr(Expr::symbol(symbol.name())),
                PyExpr::from_expr(Expr::from_normalized_rational(value.clone())),
            )?;
        }
        rows.append(row)?;
    }
    Ok(rows.into_any().unbind())
}

/// Solves a linear system with exact rational or rational-parameter coefficients.
///
/// Domain guards involving only parameters (independent of the solved variables)
/// are cleared so expressions returned by `cancel` or parameter division work directly.
#[pyfunction]
pub(crate) fn linsolve<'py>(
    py: Python<'py>,
    equations: &Bound<'py, PyAny>,
    variables: &Bound<'py, PyAny>,
) -> PyResult<Py<PyAny>> {
    let expressions = collect_equations(equations)?;
    let declared = collect_variables(variables)?;
    let rows = py
        .detach(|| exact::solve_linear(&expressions, &declared))
        .map_err(PyErrorMapping::into_py_err)?;
    let list = PyList::empty(py);
    for row in rows {
        let entry = PyDict::new(py);
        for (variable, expression) in row {
            entry.set_item(
                PyExpr::from_expr(Expr::symbol(variable.name())),
                PyExpr::from_expr(expression),
            )?;
        }
        list.append(entry)?;
    }
    Ok(list.into_any().unbind())
}

fn collect_equations(value: &Bound<'_, PyAny>) -> PyResult<Vec<Expr>> {
    if value.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(
            "equations must be an expression, an Eq, or an iterable of either",
        ));
    }
    if let Some(expression) = try_coerce_equation(value)? {
        return Ok(vec![expression]);
    }
    let mut expressions = Vec::new();
    for equation in value.try_iter()? {
        symrs::check_cancelled().map_err(symrs_error)?;
        expressions.push(coerce_equation(&equation?)?);
    }
    Ok(expressions)
}

fn collect_variables(value: &Bound<'_, PyAny>) -> PyResult<Vec<Symbol>> {
    if value.is_instance_of::<PyString>() || value.cast::<PyExpr>().is_ok() {
        return Ok(vec![PyExpr::coerce_symbol(value)?]);
    }
    let mut variables = Vec::new();
    for variable in value.try_iter()? {
        symrs::check_cancelled().map_err(symrs_error)?;
        variables.push(PyExpr::coerce_symbol(&variable?)?);
    }
    Ok(variables)
}
