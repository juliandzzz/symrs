//! Automatic sector decomposition and Laurent epsilon-expansion for loop integrals.

use std::collections::BTreeMap;

use num_rational::BigRational;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::Expr;
use symrs_algebra::Symbol;
use symrs_hep::sector::{
    Sector, SectorDecomposition, SectorIntegrand, SectorLaurent, SectorOptions,
};

use super::super::{graph::PySymanzikPolynomials, rational_object};
use crate::core::PyExpr;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySectorDecomposition>()?;
    module.add_class::<PySector>()?;
    module.add_class::<PySectorLaurent>()?;
    module.add_class::<PySectorIntegrand>()?;
    Ok(())
}

/// Endpoint-resolved unit-cube charts for a scalar Feynman integral.
#[pyclass(frozen, name = "SectorDecomposition", module = "symrs.hep")]
struct PySectorDecomposition(SectorDecomposition);

#[pymethods]
impl PySectorDecomposition {
    #[staticmethod]
    #[pyo3(signature = (symanzik, powers, dimension = 4, max_depth = 32))]
    fn from_symanzik(
        py: Python<'_>,
        symanzik: &PySymanzikPolynomials,
        powers: Vec<u32>,
        dimension: i32,
        max_depth: usize,
    ) -> PyResult<Self> {
        let options = SectorOptions::default().with_max_depth(max_depth);
        py.detach(|| {
            SectorDecomposition::from_symanzik(symanzik.as_inner(), &powers, dimension, options)
        })
        .map(Self)
        .map_err(sector_error)
    }

    #[getter]
    fn sectors(&self) -> Vec<PySector> {
        self.0.sectors().iter().cloned().map(PySector).collect()
    }

    /// Expands through the given epsilon order, including poles.
    fn laurent(&self, py: Python<'_>, max_eps_order: i32) -> PyResult<PySectorLaurent> {
        py.detach(|| self.0.laurent(max_eps_order))
            .map(PySectorLaurent)
            .map_err(sector_error)
    }
}

/// A primary or recursively decomposed unit-cube chart.
#[pyclass(frozen, name = "Sector", module = "symrs.hep")]
struct PySector(Sector);

#[pymethods]
impl PySector {
    /// Zero-based index of the largest original Feynman parameter.
    #[getter]
    fn primary_parameter(&self) -> usize {
        self.0.primary_parameter()
    }

    #[getter]
    fn variables(&self) -> Vec<PyExpr> {
        sector_variables(self.0.variables())
    }

    #[getter]
    fn u(&self) -> PyExpr {
        PyExpr::from_expr(self.0.u().clone())
    }

    #[getter]
    fn f(&self) -> PyExpr {
        PyExpr::from_expr(self.0.f().clone())
    }

    /// Ordered `(constant, epsilon_coefficient)` pairs for the chart variables.
    #[getter]
    fn exponents(&self, py: Python<'_>) -> PyResult<Vec<(Py<PyAny>, i64)>> {
        self.0
            .exponents()
            .iter()
            .map(|exponent| {
                let constant = BigRational::new(exponent.constant_twice().into(), 2.into());
                Ok((rational_object(py, &constant)?, exponent.epsilon()))
            })
            .collect()
    }
}

/// Laurent coefficients as sums of convergent integrals.
#[pyclass(frozen, name = "SectorLaurent", module = "symrs.hep")]
struct PySectorLaurent(SectorLaurent);

#[pymethods]
impl PySectorLaurent {
    #[getter]
    fn coefficients(&self) -> BTreeMap<i32, Vec<PySectorIntegrand>> {
        self.0
            .coefficients()
            .iter()
            .map(|(&order, terms)| {
                (
                    order,
                    terms.iter().cloned().map(PySectorIntegrand).collect(),
                )
            })
            .collect()
    }

    /// Estimates each coefficient at real Euclidean kinematics.
    #[pyo3(signature = (kinematics, quadrature_order = 16))]
    fn evaluate(
        &self,
        py: Python<'_>,
        kinematics: BTreeMap<String, f64>,
        quadrature_order: usize,
    ) -> PyResult<BTreeMap<i32, f64>> {
        let kinematics = kinematics
            .into_iter()
            .map(|(name, value)| (Symbol::new(name), value))
            .collect();
        py.detach(|| self.0.evaluate(&kinematics, quadrature_order))
            .map_err(sector_error)
    }
}

/// A single integral contribution to one epsilon coefficient.
#[pyclass(frozen, name = "SectorIntegrand", module = "symrs.hep")]
struct PySectorIntegrand(SectorIntegrand);

#[pymethods]
impl PySectorIntegrand {
    #[getter]
    fn variables(&self) -> Vec<PyExpr> {
        sector_variables(self.0.variables())
    }

    #[getter]
    fn expression(&self) -> PyExpr {
        PyExpr::from_expr(self.0.expression().clone())
    }
}

fn sector_variables(variables: &[Symbol]) -> Vec<PyExpr> {
    variables
        .iter()
        .map(|symbol| PyExpr::from_expr(Expr::symbol(symbol.name())))
        .collect()
}

fn sector_error(error: symrs_hep::sector::SectorError) -> PyErr {
    PyValueError::new_err(error.to_string())
}
