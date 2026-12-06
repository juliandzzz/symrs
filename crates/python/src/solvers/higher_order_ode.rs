//! Exact scalar linear ODEs and local series solutions.

use pyo3::exceptions::{PyNotImplementedError, PyOverflowError};
use pyo3::prelude::*;
use symrs::Expr;
use symrs::math::higher_order_ode::{
    HigherOrderOdeError, NthOrderOdeSolution, OdePowerSeriesSolution, solve_nth_order_constant_ode,
    solve_ode_power_series as solve_series,
};

use super::coerce_coefficients;
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyNthOrderOdeSolution>()?;
    module.add_class::<PyOdePowerSeriesSolution>()?;
    module.add_function(wrap_pyfunction!(solve_nth_order_ode, module)?)?;
    module.add_function(wrap_pyfunction!(solve_ode_power_series, module)?)
}

/// Solve sum(coeffs[j] * y^(j)) = forcing for y = func(var).
///
/// Give exact rational coefficients in ascending derivative order. Supported
/// forcing terms include polynomial/exponential/harmonic modes and squared
/// sine or cosine. For a second-order operator, phase-matched secants and
/// cosecants retain their pole restrictions, and affine impulses at nonnegative
/// times give a causal distributional response on var >= 0.
#[pyfunction]
fn solve_nth_order_ode(
    py: Python<'_>,
    coeffs: &Bound<'_, PyAny>,
    forcing: &Bound<'_, PyAny>,
    func: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
) -> PyResult<PyNthOrderOdeSolution> {
    let coeffs = coerce_coefficients(coeffs)?;
    let forcing = PyExpr::coerce_expr(forcing)?;
    let func = PyExpr::coerce_symbol(func)?;
    let var = PyExpr::coerce_symbol(var)?;
    py.detach(|| solve_nth_order_constant_ode(&coeffs, &forcing, &func, &var))
        .map(PyNthOrderOdeSolution)
        .map_err(ode_error)
}

/// Construct two local series for p0*y + p1*y' + p2*y'' = 0.
///
/// Give (p0, p1, p2) as univariate rational functions over Q, or expressions
/// with exact rational Taylor jets at an ordinary point, and rational center x0.
/// The order counts retained terms from each base exponent, not an absolute
/// power cutoff. Fractional, oscillatory and logarithmic series use var > x0.
/// Returns an OdePowerSeriesSolution.
#[pyfunction]
fn solve_ode_power_series(
    py: Python<'_>,
    ode_coeffs: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    x0: &Bound<'_, PyAny>,
    order: usize,
) -> PyResult<PyOdePowerSeriesSolution> {
    let ode_coeffs = coerce_coefficients(ode_coeffs)?;
    let var = PyExpr::coerce_symbol(var)?;
    let x0 = PyExpr::coerce_expr(x0)?;
    py.detach(|| solve_series(&ode_coeffs, &var, &x0, order))
        .map(PyOdePowerSeriesSolution)
        .map_err(ode_error)
}

/// Exact solution of a scalar, real constant-coefficient linear ODE.
#[pyclass(frozen, name = "NthOrderOdeSolution", module = "symrs")]
struct PyNthOrderOdeSolution(NthOrderOdeSolution);

#[pymethods]
impl PyNthOrderOdeSolution {
    fn _repr_latex_(&self) -> String {
        inline_math(&latex(self.0.expression()))
    }

    /// Particular solution plus an arbitrary linear combination of the basis.
    #[getter]
    fn expr(&self) -> PyExpr {
        PyExpr::from_expr(self.0.expression().clone())
    }

    /// One solution to the forced equation (zero for zero forcing).
    #[getter]
    fn particular_solution(&self) -> PyExpr {
        PyExpr::from_expr(self.0.particular_solution().clone())
    }

    /// Fundamental real basis of the homogeneous equation.
    #[getter]
    fn homogeneous_basis(&self) -> Vec<PyExpr> {
        self.0
            .homogeneous_basis()
            .iter()
            .cloned()
            .map(PyExpr::from_expr)
            .collect()
    }

    /// Fresh arbitrary constant symbols, in the same order as the basis.
    #[getter]
    fn integration_constants(&self) -> Vec<PyExpr> {
        self.0
            .integration_constants()
            .iter()
            .map(|symbol| PyExpr::from_expr(Expr::symbol(symbol.name())))
            .collect()
    }
}

/// Two normalized formal solutions at a point of a second-order linear ODE.
#[pyclass(frozen, name = "OdePowerSeriesSolution", module = "symrs")]
struct PyOdePowerSeriesSolution(OdePowerSeriesSolution);

#[pymethods]
impl PyOdePowerSeriesSolution {
    fn _repr_latex_(&self) -> String {
        let basis = self
            .0
            .basis()
            .iter()
            .map(latex)
            .collect::<Vec<_>>()
            .join(", ");
        inline_math(&format!(r"\text{{Truncated basis: }}\left({basis}\right)"))
    }

    /// The two truncated basis expressions without a remainder term.
    #[getter]
    fn basis(&self) -> Vec<PyExpr> {
        self.0
            .basis()
            .iter()
            .cloned()
            .map(PyExpr::from_expr)
            .collect()
    }

    /// Indicial exponents in basis order, or the upper/lower root for the
    /// real and imaginary modes of a nonreal pair, respectively.
    #[getter]
    fn base_exponents(&self) -> Vec<PyExpr> {
        self.0
            .base_exponents()
            .iter()
            .cloned()
            .map(PyExpr::from_expr)
            .collect()
    }
}

fn ode_error(error: HigherOrderOdeError) -> PyErr {
    match error {
        HigherOrderOdeError::ResourceLimit(_) => PyOverflowError::new_err(error.to_string()),
        HigherOrderOdeError::UnsupportedForcing
        | HigherOrderOdeError::UnsupportedDomain
        | HigherOrderOdeError::IrregularSingularPoint => {
            PyNotImplementedError::new_err(error.to_string())
        }
        _ => symrs_error(error),
    }
}
