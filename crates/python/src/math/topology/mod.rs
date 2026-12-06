//! Python bindings for computational algebraic topology (`symrs.topology`).

use num_rational::BigRational;
use pyo3::Borrowed;
use pyo3::prelude::*;
use symrs_algebra::linear::normal_forms::DenseMatrix;
use symrs_topology::{Result, TopologyError};

use crate::core::PyExpr;
mod complex;
mod fundamental;
mod homological;
mod homology;
mod knots;
mod morse;
mod persistence;
mod spectral;
mod steenrod;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    complex::register(module)?;
    homology::register(module)?;
    persistence::register(module)?;
    morse::register(module)?;
    fundamental::register(module)?;
    homological::register(module)?;
    spectral::register(module)?;
    knots::register(module)?;
    steenrod::register(module)
}

/// A row-major matrix, including the shape of an empty matrix.
type Matrix<T> = (usize, usize, Vec<T>);

fn matrix<T>((rows, cols, values): Matrix<T>) -> Result<DenseMatrix<T>> {
    DenseMatrix::new(rows, cols, values).map_err(TopologyError::from)
}

fn matrix_data<T: Clone>(matrix: &DenseMatrix<T>) -> Matrix<T> {
    (matrix.rows(), matrix.cols(), matrix.as_slice().to_vec())
}

struct Rational(BigRational);

impl<'a, 'py> FromPyObject<'a, 'py> for Rational {
    type Error = PyErr;

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        PyExpr::coerce_rational(&value).map(Self)
    }
}
