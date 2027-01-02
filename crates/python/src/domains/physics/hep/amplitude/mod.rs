//! Tree-level amplitude assembly.

mod positive_geometry;

pub(super) use positive_geometry::register;

use crate::support::symrs_error;
use pyo3::prelude::*;
use symrs_hep::amplitude::{AmplitudeOptions, tree_squared_amplitude};
use symrs_hep::{Dimension, Dimensions};

use crate::core::PyExpr;

use super::model::PyProcess;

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
    let py = process.py();
    let process = process.process();
    crate::support::cancel::run_detach(py, || {
        tree_squared_amplitude(process, &options)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    })
}
