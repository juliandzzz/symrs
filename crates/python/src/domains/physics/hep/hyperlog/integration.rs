//! Python settings, integration entrypoints, and linear-reducibility reports.

use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs_algebra::Polynomial;
use symrs_hep::hyperlog::fubini::{
    LinearOrder, LinearReducibilityOptions, LinearReducibilityReport,
    find_linear_integration_order as rust_find_linear_integration_order,
};
use symrs_hep::hyperlog::integrate::{
    IntegrationSettings, ParametricIntegrateOptions, integrate_parametric_with,
    integrate_zero_to_infinity_with,
};

use crate::algebra::PyPolynomial;
use crate::core::{Expr, PyExpr, Symbol};
use crate::support::symrs_error;

use super::read_polynomial;

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyIntegrationSettings>()?;
    m.add_class::<PyLinearReducibilityReport>()?;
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
    py.detach(|| integrate_zero_to_infinity_with(&expression, &variable, &settings.inner))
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
    let options = ParametricIntegrateOptions::default().with_settings(settings.inner);
    py.detach(|| integrate_parametric_with(&expression, &variables, &options))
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
    let options = ParametricIntegrateOptions::default()
        .with_settings(settings.inner)
        .with_search(LinearReducibilityOptions::default());
    py.detach(|| integrate_parametric_with(&expression, &variables, &options))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Strongly typed result of linear-reducibility analysis for a polynomial alphabet or Feynman graph.
#[pyclass(frozen, name = "LinearReducibilityReport", module = "symrs.hep")]
#[derive(Clone)]
pub(in crate::domains::physics::hep) struct PyLinearReducibilityReport {
    reducible: bool,
    explored_states: usize,
    order: Vec<Symbol>,
    stage_alphabets: Vec<Vec<Polynomial>>,
    best_prefix: Vec<Symbol>,
    remaining_variables: Vec<Symbol>,
    obstructing_polynomials: Vec<Polynomial>,
}

#[pymethods]
impl PyLinearReducibilityReport {
    /// Whether a complete linearly reducible integration order was found.
    #[getter]
    fn reducible(&self) -> bool {
        self.reducible
    }

    /// Number of search states explored.
    #[getter]
    fn explored_states(&self) -> usize {
        self.explored_states
    }

    /// Valid integration order (empty when obstructed).
    #[getter]
    fn order(&self) -> Vec<PyExpr> {
        python_symbols(&self.order)
    }

    /// Compatibility alphabets at each integration stage (empty when obstructed).
    #[getter]
    fn stage_alphabets(&self) -> PyResult<Vec<Vec<PyPolynomial>>> {
        self.stage_alphabets
            .iter()
            .cloned()
            .map(python_polynomials)
            .collect()
    }

    /// Longest linearly reducible variable prefix found before obstruction.
    #[getter]
    fn best_prefix(&self) -> Vec<PyExpr> {
        python_symbols(&self.best_prefix)
    }

    /// Variables left unintegrated when obstructed.
    #[getter]
    fn remaining_variables(&self) -> Vec<PyExpr> {
        python_symbols(&self.remaining_variables)
    }

    /// Nonlinear polynomials obstructing further linear integration.
    #[getter]
    fn obstructing_polynomials(&self) -> PyResult<Vec<PyPolynomial>> {
        python_polynomials(self.obstructing_polynomials.clone())
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.reducible == other.reducible
            && self.explored_states == other.explored_states
            && self.order == other.order
            && self.stage_alphabets == other.stage_alphabets
            && self.best_prefix == other.best_prefix
            && self.remaining_variables == other.remaining_variables
            && self.obstructing_polynomials == other.obstructing_polynomials
    }

    fn __repr__(&self) -> String {
        if self.reducible {
            let order = self
                .order
                .iter()
                .map(Symbol::name)
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "LinearReducibilityReport(reducible=True, order=[{order}], explored_states={})",
                self.explored_states
            )
        } else {
            format!(
                "LinearReducibilityReport(reducible=False, remaining={}, obstructions={}, explored_states={})",
                self.remaining_variables.len(),
                self.obstructing_polynomials.len(),
                self.explored_states
            )
        }
    }

    fn _repr_html_(&self) -> String {
        let status = if self.reducible {
            "Linearly reducible"
        } else {
            "Obstructed"
        };
        let mut rows = vec![("Explored states", self.explored_states.to_string())];
        if self.reducible {
            rows.push((
                "Order",
                self.order
                    .iter()
                    .map(Symbol::name)
                    .collect::<Vec<_>>()
                    .join(" -> "),
            ));
            rows.push(("Stages", self.stage_alphabets.len().to_string()));
        } else {
            rows.push((
                "Remaining variables",
                self.remaining_variables
                    .iter()
                    .map(Symbol::name)
                    .collect::<Vec<_>>()
                    .join(", "),
            ));
            rows.push((
                "Obstructing polynomials",
                self.obstructing_polynomials.len().to_string(),
            ));
        }
        crate::display::html::card("LinearReducibilityReport", status, &rows)
    }
}

/// Search for a linearly reducible order of the given Polynomial or exact Expr inputs.
#[pyfunction]
fn find_linear_integration_order(
    py: Python<'_>,
    polynomials: &Bound<'_, PyAny>,
    vars: &Bound<'_, PyAny>,
) -> PyResult<PyLinearReducibilityReport> {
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
    Ok(linear_reducibility_report(report))
}

pub(in crate::domains::physics::hep) fn linear_reducibility_report(
    report: LinearReducibilityReport,
) -> PyLinearReducibilityReport {
    let explored_states = report.explored_states;
    match report.order {
        LinearOrder::Reducible {
            order,
            stage_alphabets,
        } => PyLinearReducibilityReport {
            reducible: true,
            explored_states,
            order,
            stage_alphabets,
            best_prefix: Vec::new(),
            remaining_variables: Vec::new(),
            obstructing_polynomials: Vec::new(),
        },
        LinearOrder::Obstructed {
            best_prefix,
            remaining_variables,
            obstructing_polynomials,
        } => PyLinearReducibilityReport {
            reducible: false,
            explored_states,
            order: Vec::new(),
            stage_alphabets: Vec::new(),
            best_prefix,
            remaining_variables,
            obstructing_polynomials,
        },
    }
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
