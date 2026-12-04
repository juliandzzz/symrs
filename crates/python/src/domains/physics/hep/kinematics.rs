//! On-shell Mandelstam kinematics and exact external Gram matrices.

use std::collections::HashMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_hep::{Gram4dStatus, Kinematics, MultiPointKinematics, MultiPointKinematicsError};

use crate::core::{Expr, PyExpr};

use super::dirac::{PyMomentum, coerce_momentum};

/// A 2 to 2 scattering configuration with Mandelstam invariants.
#[pyclass(frozen, name = "Kinematics", module = "symrs.hep")]
#[derive(Clone)]
pub struct PyKinematics {
    pub(crate) inner: Kinematics,
}

#[pymethods]
impl PyKinematics {
    #[new]
    #[pyo3(signature = (masses = None))]
    fn new(masses: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let Some(masses) = masses else {
            return Ok(Self {
                inner: Kinematics::massless(),
            });
        };
        let masses = masses
            .try_iter()?
            .map(|mass| PyExpr::coerce_expr(&mass?))
            .collect::<PyResult<Vec<_>>>()?;
        let masses = masses.try_into().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("masses must contain exactly four masses")
        })?;
        Ok(Self {
            inner: Kinematics::new(masses),
        })
    }

    /// Mandelstam s.
    #[getter]
    fn s(&self) -> PyExpr {
        PyExpr::from_expr(self.inner.s())
    }

    /// Mandelstam t.
    #[getter]
    fn t(&self) -> PyExpr {
        PyExpr::from_expr(self.inner.t())
    }

    /// Mandelstam u.
    #[getter]
    fn u(&self) -> PyExpr {
        PyExpr::from_expr(self.inner.u())
    }

    /// Squared masses of the four legs.
    #[getter]
    fn masses(&self) -> Vec<PyExpr> {
        self.inner
            .masses()
            .iter()
            .cloned()
            .map(PyExpr::from_expr)
            .collect()
    }

    /// Momentum objects for the four legs.
    #[getter]
    fn momenta(&self) -> Vec<PyMomentum> {
        self.inner
            .momenta()
            .iter()
            .cloned()
            .map(|inner| PyMomentum { inner })
            .collect()
    }

    /// Exact inner product of two legs.
    fn dot(&self, left: &Bound<'_, PyAny>, right: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let left = coerce_momentum(left)?;
        let right = coerce_momentum(right)?;
        self.inner
            .dot(&left, &right)
            .map(PyExpr::from_expr)
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }

    /// Rewrites dot products in an expression as Mandelstam invariants.
    fn reduce(&self, expression: &PyExpr) -> PyResult<PyExpr> {
        self.inner
            .reduce(&expression.inner)
            .map(PyExpr::from_expr)
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }

    /// The identity s + t + u = sum of squared masses.
    fn mandelstam_relation(&self) -> PyExpr {
        PyExpr::from_expr(self.inner.mandelstam_relation())
    }

    /// Momentum of a named leg.
    fn momentum(&self, name: &str) -> Option<PyMomentum> {
        self.inner
            .momenta()
            .iter()
            .find(|momentum| momentum.name() == name)
            .cloned()
            .map(|inner| PyMomentum { inner })
    }

    /// Invariant two-body flux 4 sqrt((p0.p1)^2 - p0^2 p1^2).
    fn flux(&self, p0: &Bound<'_, PyAny>, p1: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let p0 = coerce_momentum(p0)?;
        let p1 = coerce_momentum(p1)?;
        self.inner
            .flux(&p0, &p1)
            .map(PyExpr::from_expr)
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }

    fn __repr__(&self) -> String {
        format!(
            "Kinematics(masses={:?})",
            self.inner
                .masses()
                .iter()
                .map(|mass| mass.to_string())
                .collect::<Vec<_>>()
        )
    }
}

/// On-shell kinematics for three or more legs, indexed from zero.
#[pyclass(frozen, name = "MultiPointKinematics", module = "symrs.hep")]
pub struct PyMultiPointKinematics {
    inner: MultiPointKinematics,
}

#[pymethods]
impl PyMultiPointKinematics {
    /// Defaults to all-outgoing signs and momentum names p1, p2, and so on.
    #[new]
    #[pyo3(signature = (mass_squares, signs = None, momenta = None))]
    fn new(
        py: Python<'_>,
        mass_squares: &Bound<'_, PyAny>,
        signs: Option<Vec<i8>>,
        momenta: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mass_squares = mass_squares
            .try_iter()?
            .map(|mass| PyExpr::coerce_expr(&mass?))
            .collect::<PyResult<Vec<_>>>()?;
        let signs = signs.unwrap_or_else(|| vec![1; mass_squares.len()]);
        let momenta = momenta
            .map(|momenta| {
                momenta
                    .try_iter()?
                    .map(|momentum| coerce_momentum(&momentum?))
                    .collect::<PyResult<Vec<_>>>()
            })
            .transpose()?;
        let inner = py
            .detach(|| match momenta {
                Some(momenta) => MultiPointKinematics::with_momenta(momenta, mass_squares, signs),
                None => MultiPointKinematics::new(mass_squares, signs),
            })
            .map_err(kinematics_error)?;
        Ok(Self { inner })
    }

    #[getter]
    fn momenta(&self) -> Vec<PyMomentum> {
        self.inner
            .momenta()
            .iter()
            .cloned()
            .map(|inner| PyMomentum { inner })
            .collect()
    }

    #[getter]
    fn mass_squares(&self) -> Vec<PyExpr> {
        self.inner
            .mass_squares()
            .iter()
            .cloned()
            .map(PyExpr::from_expr)
            .collect()
    }

    #[getter]
    fn signs(&self) -> Vec<i8> {
        self.inner.signs().to_vec()
    }

    /// Independent pair invariants as ((i, j), expression) entries.
    fn basis(&self) -> Vec<((usize, usize), PyExpr)> {
        self.inner
            .basis()
            .iter()
            .map(|(legs, invariant)| (*legs, PyExpr::from_expr(invariant.clone())))
            .collect()
    }

    /// The invariant built from the signed sum of the two indicated momenta.
    fn invariant(&self, i: usize, j: usize) -> PyResult<PyExpr> {
        self.inner
            .invariant(i, j)
            .map(PyExpr::from_expr)
            .map_err(kinematics_error)
    }

    /// Inner product of the raw momenta p and q, without leg signs.
    fn dot(&self, p: &Bound<'_, PyAny>, q: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        self.inner
            .dot(&coerce_momentum(p)?, &coerce_momentum(q)?)
            .map(PyExpr::from_expr)
            .map_err(kinematics_error)
    }

    fn dot_indexed(&self, i: usize, j: usize) -> PyResult<PyExpr> {
        self.inner
            .dot_indexed(i, j)
            .map(PyExpr::from_expr)
            .map_err(kinematics_error)
    }

    fn reduce(&self, py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let expr = PyExpr::coerce_expr(expr)?;
        py.detach(|| self.inner.reduce(&expr))
            .map(PyExpr::from_expr)
            .map_err(kinematics_error)
    }

    fn gram_matrix(&self, subset: Vec<usize>) -> PyResult<Vec<Vec<PyExpr>>> {
        self.inner
            .gram_matrix(&subset)
            .map(|rows| {
                rows.into_iter()
                    .map(|row| row.into_iter().map(PyExpr::from_expr).collect())
                    .collect()
            })
            .map_err(kinematics_error)
    }

    fn gram_determinant(&self, py: Python<'_>, subset: Vec<usize>) -> PyResult<PyExpr> {
        py.detach(|| self.inner.gram_determinant(&subset))
            .map(PyExpr::from_expr)
            .map_err(kinematics_error)
    }

    /// Returns "satisfied", "violated", or "unresolved" for the specialized Gram rank.
    fn check_gram_4d(
        &self,
        py: Python<'_>,
        specialization: &Bound<'_, PyAny>,
    ) -> PyResult<&'static str> {
        let entries = specialization.call_method0("items")?;
        let mut substitutions = HashMap::new();
        for entry in entries.try_iter()? {
            let (symbol, value) = entry?.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()?;
            let symbol = match symbol.extract::<String>() {
                Ok(name) => Expr::symbol(name),
                Err(_) => PyExpr::coerce_expr(&symbol)?,
            };
            substitutions.insert(symbol, PyExpr::coerce_expr(&value)?);
        }
        let status = py
            .detach(|| self.inner.check_gram_4d(&substitutions))
            .map_err(kinematics_error)?;
        Ok(match status {
            Gram4dStatus::Satisfied => "satisfied",
            Gram4dStatus::Violated => "violated",
            Gram4dStatus::Unresolved => "unresolved",
        })
    }
}

fn kinematics_error(error: MultiPointKinematicsError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyKinematics>()?;
    module.add_class::<PyMultiPointKinematics>()?;
    Ok(())
}
