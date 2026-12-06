//! Exact strong-coupling series for Wilson loops and Creutz ratios.

use pyo3::prelude::*;
use symrs_qft::lattice::{CreutzSeries, WilsonLattice, WilsonSeries};

use super::{fractions, polynomial_latex};
use crate::coerce::fraction;
use crate::core::latex::{inline_math, rational_latex};
use crate::display::html::card;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyWilsonLattice>()?;
    module.add_class::<PyWilsonSeries>()?;
    module.add_class::<PyCreutzSeries>()?;
    Ok(())
}

/// Infinite hypercubic SU(N) lattice with weight exp[(β/N) Re Tr Uₚ].
#[pyclass(frozen, eq, name = "WilsonLattice", module = "symrs.qft.lattice")]
#[derive(PartialEq)]
struct PyWilsonLattice(WilsonLattice);

#[pymethods]
impl PyWilsonLattice {
    #[new]
    fn new(colors: usize, dimension: usize) -> PyResult<Self> {
        WilsonLattice::new(colors, dimension)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn max_relative_order(&self) -> usize {
        self.0.max_relative_order()
    }

    /// Planar rectangular Wilson loop. A zero side gives the constant one.
    fn rectangle(
        &self,
        py: Python<'_>,
        width: usize,
        height: usize,
        relative_order: usize,
    ) -> PyResult<PyWilsonSeries> {
        py.detach(|| self.0.rectangle(width, height, relative_order))
            .map(PyWilsonSeries)
            .map_err(symrs_error)
    }

    fn string_tension(&self, py: Python<'_>, relative_order: usize) -> PyResult<PyCreutzSeries> {
        py.detach(|| self.0.string_tension(relative_order))
            .map(PyCreutzSeries)
            .map_err(symrs_error)
    }

    fn creutz_ratio(
        &self,
        py: Python<'_>,
        width: usize,
        height: usize,
        relative_order: usize,
    ) -> PyResult<PyCreutzSeries> {
        py.detach(|| self.0.creutz_ratio(width, height, relative_order))
            .map(PyCreutzSeries)
            .map_err(symrs_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "WilsonLattice(max_relative_order={})",
            self.max_relative_order()
        )
    }

    fn _repr_html_(&self) -> String {
        card(
            "Wilson lattice",
            "Infinite hypercubic SU(N) lattice with the Wilson plaquette action",
            &[(
                "Maximum relative order",
                self.0.max_relative_order().to_string(),
            )],
        )
    }
}

/// A truncated Wilson expectation β^valuation ∑ cᵢ β^i.
#[pyclass(frozen, eq, name = "WilsonSeries", module = "symrs.qft.lattice")]
#[derive(PartialEq)]
struct PyWilsonSeries(WilsonSeries);

#[pymethods]
impl PyWilsonSeries {
    #[getter]
    fn valuation(&self) -> usize {
        self.0.valuation()
    }

    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.coefficients())
    }

    fn __repr__(&self) -> String {
        format!(
            "WilsonSeries(valuation={}, relative_order={})",
            self.valuation(),
            self.0.coefficients().len() - 1
        )
    }

    fn _repr_latex_(&self) -> String {
        let valuation = self.0.valuation();
        let coefficients = self.0.coefficients();
        let series = polynomial_latex("beta", coefficients);
        let next = coefficients.len();
        let body = format!(r#"{series}+\mathcal{{O}}(\beta^{{{next}}})"#);
        let body = if valuation == 0 {
            body
        } else {
            format!(r#"\beta^{{{valuation}}}\left({body}\right)"#)
        };
        inline_math(&body)
    }
}

/// A truncated series −log(β × leading_scale) + ∑ cᵢ β^i.
#[pyclass(frozen, eq, name = "CreutzSeries", module = "symrs.qft.lattice")]
#[derive(PartialEq)]
struct PyCreutzSeries(CreutzSeries);

#[pymethods]
impl PyCreutzSeries {
    #[getter]
    fn leading_scale(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.leading_scale())
    }

    #[getter]
    fn analytic_coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.analytic_coefficients())
    }

    fn __repr__(&self) -> String {
        format!(
            "CreutzSeries(leading_scale={}, relative_order={})",
            self.0.leading_scale(),
            self.0.analytic_coefficients().len() - 1
        )
    }

    fn _repr_latex_(&self) -> String {
        let analytic = self.0.analytic_coefficients();
        inline_math(&format!(
            r#"-\log\!\left(\beta\cdot{}\right)+\left({}\right)+\mathcal{{O}}(\beta^{{{}}})"#,
            rational_latex(self.0.leading_scale()),
            polynomial_latex("beta", analytic),
            analytic.len()
        ))
    }
}
