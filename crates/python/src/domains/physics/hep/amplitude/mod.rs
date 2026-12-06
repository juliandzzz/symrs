//! Tree-level amplitude assembly.

mod positive_geometry;

pub(super) use positive_geometry::register;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_hep::amplitude::{AmplitudeOptions, tree_squared_amplitude};
use symrs_hep::{Dimension, Dimensions};

use crate::core::PyExpr;

use super::model::PyProcess;

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// Spin- and polarization-summed squared tree amplitude.
#[pyfunction]
#[pyo3(signature = (process, dimension = None))]
pub fn tree_amplitude_squared(
    process: PyRef<'_, PyProcess>,
    dimension: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyExpr> {
    let options = match dimension {
        Some(dimension) => AmplitudeOptions {
            dimensions: Dimensions::new(
                super::dirac::dimension_from(dimension)?,
                Dimension::symbolic("Nc"),
            ),
        },
        None => AmplitudeOptions::default(),
    };
    tree_squared_amplitude(process.process(), &options)
        .map(PyExpr::from_expr)
        .map_err(value_error)
}
