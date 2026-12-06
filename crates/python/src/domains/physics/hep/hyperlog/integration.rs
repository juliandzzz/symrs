//! Python settings, integration entrypoints, and linear-reducibility reports.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};
use symrs_algebra::Polynomial;
use symrs_hep::hyperlog::fubini::{
    LinearOrder, LinearReducibilityOptions, LinearReducibilityReport,
    find_linear_integration_order as rust_find_linear_integration_order,
};
use symrs_hep::hyperlog::integrate::{
    IntegrationSettings, integrate_parametric_auto_with_settings,
    integrate_parametric_with_settings, integrate_zero_to_infinity_with_settings,
};

use crate::algebra::PyPolynomial;
use crate::core::{Expr, PyExpr, Symbol};
use crate::support::symrs_error;

use super::read_polynomial;

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyIntegrationSettings>()?;
    m.add_function(wrap_pyfunction!(integrate_zero_to_infinity, m)?)?;
    m.add_function(wrap_pyfunction!(integrate_parametric, m)?)?;
    m.add_function(wrap_pyfunction!(integrate_parametric_auto, m)?)?;
    m.add_function(wrap_pyfunction!(find_linear_integration_order, m)?)?;
    Ok(())
}

/// Exact Euclidean integration controls. `max_weight=None` uses the native default.
#[pyclass(frozen, eq, name = "IntegrationSettings", module = "symrs.hep")]
#[derive(Eq, PartialEq)]
struct PyIntegrationSettings {
    inner: IntegrationSettings,
}

#[pymethods]
impl PyIntegrationSettings {
    #[new]
    #[pyo3(signature = (*, check_divergences = true, max_weight = None, rationalize = false))]
    fn new(check_divergences: bool, max_weight: Option<usize>, rationalize: bool) -> Self {
        Self {
            inner: IntegrationSettings {
                check_divergences,
                max_weight: max_weight.unwrap_or_else(|| IntegrationSettings::default().max_weight),
                rationalize,
            },
        }
    }

    /// Whether to reject uncanceled endpoint divergences.
    #[getter]
    fn check_divergences(&self) -> bool {
        self.inner.check_divergences
    }

    /// Effective maximum active hyperlogarithm weight.
    #[getter]
    fn max_weight(&self) -> usize {
        self.inner.max_weight
    }

    /// Whether to try a contour-certified quadratic coordinate change.
    #[getter]
    fn rationalize(&self) -> bool {
        self.inner.rationalize
    }
}

/// Integrates a rational-function combination of hyperlogarithms over `[0, infinity)`.
///
/// Input words are written `G(a1, ..., aw, x)` in the integration variable `x`;
/// `Log` factors with positive rational linear arguments are also accepted.
#[pyfunction]
#[pyo3(signature = (expr, var, check_divergences = true, *, max_weight = None, rationalize = false))]
fn integrate_zero_to_infinity(
    py: Python<'_>,
    expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    check_divergences: bool,
    max_weight: Option<usize>,
    rationalize: bool,
) -> PyResult<PyExpr> {
    let expression = PyExpr::coerce_expr(expr)?;
    let variable = PyExpr::coerce_symbol(var)?;
    let settings = PyIntegrationSettings::new(check_divergences, max_weight, rationalize);
    py.detach(|| integrate_zero_to_infinity_with_settings(&expression, &variable, &settings.inner))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Integrates in the given variable order after setting the last variable to one.
#[pyfunction]
#[pyo3(signature = (expr, vars, check_divergences = true, *, max_weight = None, rationalize = false))]
fn integrate_parametric(
    py: Python<'_>,
    expr: &Bound<'_, PyAny>,
    vars: &Bound<'_, PyAny>,
    check_divergences: bool,
    max_weight: Option<usize>,
    rationalize: bool,
) -> PyResult<PyExpr> {
    let expression = PyExpr::coerce_expr(expr)?;
    let variables = PyExpr::coerce_symbols(vars)?;
    let settings = PyIntegrationSettings::new(check_divergences, max_weight, rationalize);
    py.detach(|| integrate_parametric_with_settings(&expression, &variables, &settings.inner))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Fix the last variable to one and integrate in a certified linear order.
///
/// The certificate concerns the polynomial alphabet only, not convergence or
/// the contour. As with integrate_parametric, the caller is responsible for
/// homogeneity when using this projection for a projective integral.
#[pyfunction]
#[pyo3(signature = (expr, vars, check_divergences = true, *, max_weight = None, rationalize = false))]
fn integrate_parametric_auto(
    py: Python<'_>,
    expr: &Bound<'_, PyAny>,
    vars: &Bound<'_, PyAny>,
    check_divergences: bool,
    max_weight: Option<usize>,
    rationalize: bool,
) -> PyResult<PyExpr> {
    let expression = PyExpr::coerce_expr(expr)?;
    let variables = PyExpr::coerce_symbols(vars)?;
    let settings = PyIntegrationSettings::new(check_divergences, max_weight, rationalize);
    py.detach(|| {
        integrate_parametric_auto_with_settings(
            &expression,
            &variables,
            &settings.inner,
            &LinearReducibilityOptions::default(),
        )
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

/// Search for a linearly reducible order of the given Polynomial or exact Expr inputs.
///
/// Variables may be names or symbol expressions; unlisted symbols are parameters.
/// Returns a dict with `reducible` and `explored_states`. A successful search has
/// `order` (symbol Exprs) and `stage_alphabets` (lists of Polynomial objects).
/// An obstruction instead has `best_prefix`, `remaining_variables`, and
/// `obstructing_polynomials`. An incomplete search raises ValueError.
#[pyfunction]
fn find_linear_integration_order(
    py: Python<'_>,
    polynomials: &Bound<'_, PyAny>,
    vars: &Bound<'_, PyAny>,
) -> PyResult<Py<PyDict>> {
    let variables = PyExpr::coerce_symbols(vars)?;
    let polynomials = polynomials
        .try_iter()?
        .map(|value| read_polynomial(&value?))
        .collect::<PyResult<Vec<_>>>()?;
    let report = py
        .detach(|| {
            rust_find_linear_integration_order(
                &polynomials,
                &variables,
                &LinearReducibilityOptions::default(),
            )
        })
        .map_err(symrs_error)?;
    linear_reducibility_report(py, report)
}

pub(in crate::domains::physics::hep) fn linear_reducibility_report(
    py: Python<'_>,
    report: LinearReducibilityReport,
) -> PyResult<Py<PyDict>> {
    let output = PyDict::new(py);
    output.set_item("explored_states", report.explored_states)?;
    match report.order {
        LinearOrder::Reducible {
            order,
            stage_alphabets,
        } => {
            let alphabets = stage_alphabets
                .into_iter()
                .map(python_polynomials)
                .collect::<PyResult<Vec<_>>>()?;
            output.set_item("reducible", true)?;
            output.set_item("order", python_symbols(&order))?;
            output.set_item("stage_alphabets", alphabets)?;
        }
        LinearOrder::Obstructed {
            best_prefix,
            remaining_variables,
            obstructing_polynomials,
        } => {
            output.set_item("reducible", false)?;
            output.set_item("best_prefix", python_symbols(&best_prefix))?;
            output.set_item("remaining_variables", python_symbols(&remaining_variables))?;
            output.set_item(
                "obstructing_polynomials",
                python_polynomials(obstructing_polynomials)?,
            )?;
        }
    }
    Ok(output.unbind())
}

fn python_symbols(symbols: &[Symbol]) -> Vec<PyExpr> {
    symbols
        .iter()
        .map(|symbol| PyExpr::from_expr(Expr::symbol(symbol.name())))
        .collect()
}

fn python_polynomials(polynomials: Vec<Polynomial>) -> PyResult<Vec<PyPolynomial>> {
    polynomials
        .into_iter()
        .map(|polynomial| {
            let ring = polynomial.variables().to_vec();
            PyPolynomial::from_polynomial(polynomial, ring)
        })
        .collect()
}
