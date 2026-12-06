//! Exact Passarino–Veltman projection of symmetric Lorentz numerators.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_hep::pv::{DimensionShiftTerm, TensorReducer};
use symrs_hep::{Dimension, Dimensions, Momentum};

use crate::core::{Expr, PyExpr};

use super::super::dirac::{PyTensor, coerce_momentum};

/// An external tensor coefficient multiplying a dimension-shifted scalar integral.
#[pyclass(frozen, name = "DimensionShiftTerm", module = "symrs.hep")]
pub struct PyDimensionShiftTerm {
    inner: DimensionShiftTerm,
    dimensions: Dimensions,
}

#[pymethods]
impl PyDimensionShiftTerm {
    #[getter]
    fn tensor(&self) -> PyTensor {
        PyTensor::new(self.inner.tensor().clone(), self.dimensions.clone())
    }

    #[getter]
    fn dimension_shift(&self) -> usize {
        self.inner.dimension_shift()
    }

    #[getter]
    fn propagator_powers(&self) -> Vec<u32> {
        self.inner.propagator_powers().to_vec()
    }
}

/// Projects arbitrary-rank single- or multi-loop Lorentz moments.
#[pyclass(frozen, name = "TensorReducer", module = "symrs.hep")]
#[derive(Clone)]
pub struct PyTensorReducer {
    inner: TensorReducer,
    dimensions: Dimensions,
}

#[pymethods]
impl PyTensorReducer {
    #[new]
    #[pyo3(signature = (dimension, integrated))]
    fn new(dimension: &Bound<'_, PyAny>, integrated: &Bound<'_, PyAny>) -> PyResult<Self> {
        let dimension = dimension_expr(dimension)?;
        let integrated = momentum_basis(integrated)?
            .into_iter()
            .map(|momentum| momentum.name().to_owned())
            .collect();
        let inner = TensorReducer::new(dimension.clone(), integrated);
        let dimensions =
            Dimensions::new(Dimension::from_expr(dimension), Dimension::symbolic("Nc"));
        Ok(Self { inner, dimensions })
    }

    /// Declares the independent external momentum basis spanning the weight.
    fn with_external_momenta(&self, external: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: self
                .inner
                .clone()
                .with_external_momenta(momentum_basis(external)?),
            dimensions: self.dimensions.clone(),
        })
    }

    /// Declares an external momentum basis with a specialized exact Gram matrix.
    fn with_external_gram(
        &self,
        py: Python<'_>,
        external: &Bound<'_, PyAny>,
        gram: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let external = momentum_basis(external)?;
        let gram = gram
            .try_iter()?
            .map(|row| {
                row?.try_iter()?
                    .map(|entry| PyExpr::coerce_expr(&entry?))
                    .collect::<PyResult<Vec<_>>>()
            })
            .collect::<PyResult<Vec<_>>>()?;
        let inner = py
            .detach(|| self.inner.clone().with_external_gram(external, gram))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self {
            inner,
            dimensions: self.dimensions.clone(),
        })
    }

    /// Returns the exact determinant of the external Gram matrix.
    fn gram_determinant(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.inner.gram_determinant())
            .map(PyExpr::from_expr)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Replaces the selected indexed loop factors by their covariant moments.
    fn reduce(&self, py: Python<'_>, tensor: &PyTensor) -> PyResult<PyTensor> {
        py.detach(|| self.inner.reduce(&tensor.inner))
            .map(|inner| PyTensor::new(inner, self.dimensions.clone()))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Reduces a single-loop numerator into scalar integrals with shifted dimensions and powers.
    /// Use None to denote a zero shift for a propagator.
    fn reduce_dimension_shifted(
        &self,
        py: Python<'_>,
        expression: &PyTensor,
        propagator_shifts: &Bound<'_, PyAny>,
        powers: Vec<u32>,
    ) -> PyResult<Vec<PyDimensionShiftTerm>> {
        let shifts = propagator_shifts
            .try_iter()?
            .map(|shift| {
                let shift = shift?;
                if shift.is_none() {
                    Ok(None)
                } else {
                    coerce_momentum(&shift).map(Some)
                }
            })
            .collect::<PyResult<Vec<_>>>()?;
        let terms = py
            .detach(|| {
                self.inner
                    .reduce_dimension_shifted(&expression.inner, &shifts, &powers)
            })
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(terms
            .into_iter()
            .map(|inner| PyDimensionShiftTerm {
                inner,
                dimensions: self.dimensions.clone(),
            })
            .collect())
    }

    fn __repr__(&self) -> String {
        "TensorReducer(...)".to_owned()
    }
}

fn dimension_expr(value: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if let Ok(name) = value.extract::<String>() {
        return Ok(Expr::symbol(name));
    }
    PyExpr::coerce_expr(value)
}

fn momentum_basis(value: &Bound<'_, PyAny>) -> PyResult<Vec<Momentum>> {
    value
        .try_iter()?
        .map(|item| coerce_momentum(&item?))
        .collect()
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyTensorReducer>()?;
    module.add_class::<PyDimensionShiftTerm>()?;
    Ok(())
}
