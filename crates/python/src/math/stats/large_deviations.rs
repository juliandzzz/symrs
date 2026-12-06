//! Cumulant-generating functions and exact large-deviation rates.

use pyo3::prelude::*;
use symrs_stats::large_deviations as ld;

use super::{Distribution, piecewise_result};
use crate::coerce::{Scalar, Variable, scalars};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<CumulantGeneratingFunction>()?;
    module.add_function(wrap_pyfunction!(sanov_rate, module)?)?;
    module.add_function(wrap_pyfunction!(gartner_ellis_rate, module)?)?;
    module.add_function(wrap_pyfunction!(ctmc_occupation_cgf, module)?)?;
    module.add_function(wrap_pyfunction!(dtmc_occupation_cgf, module)?)?;
    Ok(())
}

#[pyfunction]
fn sanov_rate(py: Python<'_>, empirical: Vec<Scalar>, reference: Vec<Scalar>) -> PyResult<PyExpr> {
    py.detach(|| ld::sanov_rate(&scalars(empirical), &scalars(reference)))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

#[pyfunction]
fn gartner_ellis_rate(
    py: Python<'_>,
    limit: &CumulantGeneratingFunction,
    x: Scalar,
) -> PyResult<Py<PyAny>> {
    let result = py
        .detach(|| ld::gartner_ellis_rate(&limit.0, &x.0))
        .map_err(symrs_error)?;
    piecewise_result(py, result)
}

#[pyfunction]
fn ctmc_occupation_cgf(
    py: Python<'_>,
    tilt: Variable,
    switching: [Scalar; 2],
    rewards: [Scalar; 2],
) -> PyResult<CumulantGeneratingFunction> {
    py.detach(|| ld::ctmc_occupation_cgf(tilt.0, switching.map(|x| x.0), rewards.map(|x| x.0)))
        .map(CumulantGeneratingFunction)
        .map_err(symrs_error)
}

#[pyfunction]
fn dtmc_occupation_cgf(
    py: Python<'_>,
    tilt: Variable,
    switching: [Scalar; 2],
    rewards: [Scalar; 2],
) -> PyResult<CumulantGeneratingFunction> {
    py.detach(|| ld::dtmc_occupation_cgf(tilt.0, switching.map(|x| x.0), rewards.map(|x| x.0)))
        .map(CumulantGeneratingFunction)
        .map_err(symrs_error)
}

#[pyclass(frozen, module = "symrs.stats")]
struct CumulantGeneratingFunction(ld::CumulantGeneratingFunction);

#[pymethods]
impl CumulantGeneratingFunction {
    #[new]
    #[pyo3(signature = (expression, tilt, *, lower=None, upper=None))]
    fn new(
        py: Python<'_>,
        expression: Scalar,
        tilt: Variable,
        lower: Option<Scalar>,
        upper: Option<Scalar>,
    ) -> PyResult<Self> {
        py.detach(|| {
            ld::CumulantGeneratingFunction::from_expr(
                expression.0,
                tilt.0,
                lower.map(|x| x.0),
                upper.map(|x| x.0),
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }
    #[staticmethod]
    fn from_distribution(py: Python<'_>, law: &Distribution, tilt: Variable) -> PyResult<Self> {
        py.detach(|| ld::CumulantGeneratingFunction::from_distribution(&law.0, tilt.0))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn expression(&self) -> PyExpr {
        PyExpr::from_expr(self.0.expression().clone())
    }
    fn at(&self, py: Python<'_>, tilt: Scalar) -> PyResult<PyExpr> {
        py.detach(|| self.0.at(&tilt.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    fn cramer_rate(&self, py: Python<'_>, x: Scalar) -> PyResult<Py<PyAny>> {
        let result = py
            .detach(|| self.0.cramer_rate(&x.0))
            .map_err(symrs_error)?;
        piecewise_result(py, result)
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!("K={}", latex(self.0.expression())))
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Cumulant generating function",
            "Exact tilted log moment",
            &[("Tilt", self.0.tilt().name().to_owned())],
        )
    }
}
