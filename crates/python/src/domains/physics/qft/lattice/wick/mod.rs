//! Python access to exact, graph-annotated Wick contractions.

mod input;
mod result;

use crate::support::symrs_error;
use pyo3::prelude::*;
use symrs_qft::lattice::wick::{self, WickLimits};

pub(super) use input::{PyWickField, PyWickOperator};
use result::PyWickResult;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    input::register(module)?;
    result::register(module)?;
    module.add_function(wrap_pyfunction!(wick_contract, module)?)
}

/// Expand exact Gaussian pairings of sink followed by source and return a WickResult.
///
/// The source is not conjugated or reordered. Only equal flavors pair. If
/// isospin=True, the u/d propagator symbols are identified after matching.
/// Raise ValueError if any expansion or canonicalization limit is exceeded.
#[pyfunction(signature = (sink, source=None, *, isospin=false, max_pairings=wick::MAX_PAIRINGS))]
fn wick_contract(
    py: Python<'_>,
    sink: &PyWickOperator,
    source: Option<&PyWickOperator>,
    isospin: bool,
    max_pairings: usize,
) -> PyResult<PyWickResult> {
    py.detach(|| {
        wick::wick_contract(
            &sink.0,
            source.map(|op| &op.0),
            isospin,
            WickLimits::default().with_max_pairings(max_pairings),
        )
    })
    .map(|result| PyWickResult(result.into()))
    .map_err(symrs_error)
}
