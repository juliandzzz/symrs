//! Minimal finite exponential families in their natural coordinate chart.

use pyo3::prelude::*;
use symrs_diffgeom::Chart;
use symrs_ml::info_geom::{ExponentialFamily, InformationGeometryError};

use super::rationals;
use crate::coerce::{Rows, exprs, items, rational, symbols, wrap_exprs};
use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyExponentialFamily>()?;
    module.add_class::<PyExponentialPoint>()
}

/// A minimal exponential family with finite support.
#[pyclass(frozen, name = "ExponentialFamily", module = "symrs.ml.info_geom")]
struct PyExponentialFamily(ExponentialFamily);

#[pymethods]
impl PyExponentialFamily {
    /// Each atom is (positive carrier mass, sufficient-statistic vector).
    #[new]
    fn new(
        py: Python<'_>,
        coordinates: &Bound<'_, PyAny>,
        support: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let chart = Chart::new(symbols(coordinates)?).map_err(symrs_error)?;
        let support = items(support)?
            .map(|atom| {
                let (mass, statistics): (Bound<'_, PyAny>, Bound<'_, PyAny>) = atom?.extract()?;
                Ok((rational(&mass)?, rationals(&statistics)?))
            })
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| ExponentialFamily::new(chart, support))
            .map(Self)
            .map_err(symrs_error)
    }

    fn log_partition(&self, py: Python<'_>) -> PyExpr {
        PyExpr::from_expr(py.detach(|| self.0.log_partition()))
    }

    /// Evaluate the exact law, moments, and dual potential at natural coordinates.
    fn at(&self, py: Python<'_>, natural: &Bound<'_, PyAny>) -> PyResult<PyExponentialPoint> {
        let natural = rationals(natural)?;
        py.detach(|| -> Result<_, InformationGeometryError> {
            let point = self.0.at(&natural)?;
            Ok(PyExponentialPoint {
                log_partition: PyExpr::from_expr(point.log_partition().clone()),
                probabilities: wrap_exprs(point.probabilities().iter().cloned()),
                expectation: wrap_exprs(point.expectation()),
                dual_potential: PyExpr::from_expr(point.dual_potential()),
            })
        })
        .map_err(symrs_error)
    }

    /// Primal Bregman divergence at the two natural-coordinate points.
    fn bregman(
        &self,
        py: Python<'_>,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
    ) -> PyResult<PyExpr> {
        let (first, second) = (rationals(first)?, rationals(second)?);
        py.detach(|| self.0.bregman(&first, &second))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Dual Bregman divergence at the expectation coordinates of the supplied points.
    fn dual_bregman(
        &self,
        py: Python<'_>,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
    ) -> PyResult<PyExpr> {
        let (first, second) = (rationals(first)?, rationals(second)?);
        py.detach(|| self.0.dual_bregman(&first, &second))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Return the Fisher–Rao metric components in natural chart order.
    fn fisher_rao_metric(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| {
            let metric = self.0.fisher_rao_metric().map_err(symrs_error)?;
            let dimension = metric.dimension();
            (0..dimension)
                .map(|row| {
                    (0..dimension)
                        .map(|column| {
                            metric
                                .component(row, column)
                                .map(PyExpr::from_expr)
                                .map_err(symrs_error)
                        })
                        .collect()
                })
                .collect()
        })
    }

    /// Raise a gradient covector in the natural chart by the inverse Fisher metric.
    fn natural_gradient(
        &self,
        py: Python<'_>,
        natural: &Bound<'_, PyAny>,
        gradient: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<PyExpr>> {
        let natural = rationals(natural)?;
        let gradient = exprs(gradient)?;
        py.detach(|| self.0.at(&natural)?.natural_gradient(&gradient))
            .map(wrap_exprs)
            .map_err(symrs_error)
    }
}

/// An exact evaluation of a finite exponential family at one natural parameter.
#[pyclass(frozen, name = "ExponentialPoint", module = "symrs.ml.info_geom")]
struct PyExponentialPoint {
    log_partition: PyExpr,
    probabilities: Vec<PyExpr>,
    expectation: Vec<PyExpr>,
    dual_potential: PyExpr,
}

#[pymethods]
impl PyExponentialPoint {
    fn log_partition(&self) -> PyExpr {
        self.log_partition.clone()
    }

    fn probabilities(&self) -> Vec<PyExpr> {
        self.probabilities.clone()
    }

    fn expectation(&self) -> Vec<PyExpr> {
        self.expectation.clone()
    }

    fn dual_potential(&self) -> PyExpr {
        self.dual_potential.clone()
    }
}
