//! Exact scalar linear recurrences on integer indices.

use pyo3::exceptions::{PyNotImplementedError, PyOverflowError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs::Expr;
use symrs::math::higher_order_ode::HigherOrderOdeError;
use symrs::math::recurrence_solver::{
    FirstOrderRecurrenceSolution, LinearRecurrenceSolution, RecurrenceSolveError,
    rsolve_first_order_rational, rsolve_linear_constant,
};

use super::coerce_coefficients;
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLinearRecurrenceSolution>()?;
    module.add_class::<PyFirstOrderRecurrenceSolution>()?;
    module.add_function(wrap_pyfunction!(rsolve_linear, module)?)?;
    module.add_function(wrap_pyfunction!(rsolve_first_order, module)?)
}

/// Solve sum(coeffs[j] * a(n+j)) = forcing(n) exactly.
///
/// Give rational coefficients in ascending shift order. Initial conditions may
/// be a dict or an iterable of (integer_index, exact_value) tuples and need
/// not be consecutive. Forcing may be a sum of rational polynomials times
/// rational powers with exponent n or exp(b*n+c) with rational b and c.
/// Returns a LinearRecurrenceSolution.
#[pyfunction]
#[pyo3(signature = (coeffs, forcing, var, initial_conditions = None))]
fn rsolve_linear(
    py: Python<'_>,
    coeffs: &Bound<'_, PyAny>,
    forcing: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    initial_conditions: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyLinearRecurrenceSolution> {
    let coeffs = coerce_coefficients(coeffs)?;
    let forcing = PyExpr::coerce_expr(forcing)?;
    let var = PyExpr::coerce_symbol(var)?;
    let initial_conditions = initial_conditions
        .map(coerce_initial_conditions)
        .transpose()?
        .unwrap_or_default();
    py.detach(|| rsolve_linear_constant(&coeffs, &forcing, &var, &initial_conditions))
        .map(PyLinearRecurrenceSolution)
        .map_err(recurrence_error)
}

/// Solve p_next(n)*a(n+1) + p_curr(n)*a(n) = rhs(n) for n >= 0.
///
/// Coefficients and rhs are rational functions over Q in var. If a0 is None,
/// the solution uses a fresh arbitrary constant. The returned
/// FirstOrderRecurrenceSolution evaluates only through nonsingular steps.
#[pyfunction]
#[pyo3(signature = (p_next, p_curr, rhs, var, a0 = None))]
fn rsolve_first_order(
    py: Python<'_>,
    p_next: &Bound<'_, PyAny>,
    p_curr: &Bound<'_, PyAny>,
    rhs: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    a0: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyFirstOrderRecurrenceSolution> {
    let p_next = PyExpr::coerce_expr(p_next)?;
    let p_curr = PyExpr::coerce_expr(p_curr)?;
    let rhs = PyExpr::coerce_expr(rhs)?;
    let var = PyExpr::coerce_symbol(var)?;
    let a0 = a0.map(PyExpr::coerce_expr).transpose()?;
    py.detach(|| rsolve_first_order_rational(&p_next, &p_curr, &rhs, &var, a0.as_ref()))
        .map(PyFirstOrderRecurrenceSolution)
        .map_err(recurrence_error)
}

/// Exact solution of a scalar constant-coefficient recurrence.
#[pyclass(frozen, name = "LinearRecurrenceSolution", module = "symrs")]
struct PyLinearRecurrenceSolution(LinearRecurrenceSolution);

#[pymethods]
impl PyLinearRecurrenceSolution {
    fn _repr_latex_(&self) -> String {
        inline_math(&latex(self.0.expression()))
    }

    /// Closed form in the given index, including any free constants.
    #[getter]
    fn expr(&self) -> PyExpr {
        PyExpr::from_expr(self.0.expression().clone())
    }

    /// Independent initial values not fixed by the supplied conditions.
    #[getter]
    fn arbitrary_constants(&self) -> Vec<PyExpr> {
        self.0
            .arbitrary_constants()
            .iter()
            .map(|symbol| PyExpr::from_expr(Expr::symbol(symbol.name())))
            .collect()
    }

    /// Evaluate exactly. Negative indices require a nonzero shift-zero coefficient.
    fn value_at(&self, py: Python<'_>, index: i64) -> PyResult<PyExpr> {
        py.detach(|| self.0.value_at(index))
            .map(PyExpr::from_expr)
            .map_err(recurrence_error)
    }
}

/// Exact solution of a scalar first-order rational recurrence.
#[pyclass(frozen, name = "FirstOrderRecurrenceSolution", module = "symrs")]
struct PyFirstOrderRecurrenceSolution(FirstOrderRecurrenceSolution);

#[pymethods]
impl PyFirstOrderRecurrenceSolution {
    fn _repr_latex_(&self) -> String {
        inline_math(&latex(self.0.expression()))
    }

    /// Closed form with exact products and, if needed, a sum over inclusive bounds.
    #[getter]
    fn expr(&self) -> PyExpr {
        PyExpr::from_expr(self.0.expression().clone())
    }

    /// Whether Gosper telescoping eliminated a nonzero forcing sum.
    #[getter]
    fn uses_gosper(&self) -> bool {
        self.0.uses_gosper()
    }

    /// Evaluate exactly at a nonnegative integer, checking the preceding steps.
    fn value_at(&self, py: Python<'_>, index: u64) -> PyResult<PyExpr> {
        py.detach(|| self.0.value_at(index))
            .map(PyExpr::from_expr)
            .map_err(recurrence_error)
    }
}

fn coerce_initial_conditions(values: &Bound<'_, PyAny>) -> PyResult<Vec<(i64, Expr)>> {
    let pairs = if let Ok(mapping) = values.cast::<PyDict>() {
        mapping.items().into_any()
    } else {
        values.clone()
    };
    pairs
        .try_iter()?
        .map(|pair| {
            let (index, value) = pair?.extract::<(i64, Bound<'_, PyAny>)>()?;
            Ok((index, PyExpr::coerce_expr(&value)?))
        })
        .collect()
}

fn recurrence_error(error: RecurrenceSolveError) -> PyErr {
    match error {
        RecurrenceSolveError::DegreeLimit(_)
        | RecurrenceSolveError::Characteristic(HigherOrderOdeError::ResourceLimit(_)) => {
            PyOverflowError::new_err(error.to_string())
        }
        RecurrenceSolveError::UnsupportedForcing => {
            PyNotImplementedError::new_err(error.to_string())
        }
        _ => symrs_error(error),
    }
}
