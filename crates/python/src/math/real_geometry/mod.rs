//! Exact ordered-real formulas, cylindrical decomposition, SOS, and Wu proofs.

use pyo3::prelude::*;
use symrs::real_geometry::CadLimits;

mod cad;
mod certificates;
mod formula;
mod sample;

pub(crate) use formula::PyRealFormula;
pub(crate) use sample::{PyRealAlgebraic, PyRealDecision};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRealFormula>()?;
    module.add_function(wrap_pyfunction!(decide_real_sentence, module)?)?;
    module.add_function(wrap_pyfunction!(eliminate_quantifiers, module)?)?;
    cad::register(module)?;
    certificates::register(module)?;
    sample::register(module)
}

/// Decide a closed real formula, optionally returning a witness or counterexample path.
#[pyfunction]
#[pyo3(signature = (formula, *, max_cells=None, max_steps=None, max_sylvester_dimension=None))]
fn decide_real_sentence(
    py: Python<'_>,
    formula: &PyRealFormula,
    max_cells: Option<usize>,
    max_steps: Option<usize>,
    max_sylvester_dimension: Option<usize>,
) -> PyResult<PyRealDecision> {
    formula.decide(py, max_cells, max_steps, max_sylvester_dimension)
}

/// Return an equivalent quantifier-free formula over the real numbers.
#[pyfunction]
#[pyo3(signature = (formula, *, max_cells=None, max_steps=None, max_sylvester_dimension=None))]
fn eliminate_quantifiers(
    py: Python<'_>,
    formula: &PyRealFormula,
    max_cells: Option<usize>,
    max_steps: Option<usize>,
    max_sylvester_dimension: Option<usize>,
) -> PyResult<PyRealFormula> {
    formula.eliminate_quantifiers(py, max_cells, max_steps, max_sylvester_dimension)
}

fn build_cad_limits(
    max_cells: Option<usize>,
    max_steps: Option<usize>,
    max_sylvester_dimension: Option<usize>,
) -> CadLimits {
    let mut limits = CadLimits::default();
    if let Some(max_cells) = max_cells {
        limits = limits.with_max_cells(max_cells);
    }
    if let Some(max_steps) = max_steps {
        limits = limits.with_max_steps(max_steps);
    }
    if let Some(max_sylvester_dimension) = max_sylvester_dimension {
        limits = limits.with_max_sylvester_dimension(max_sylvester_dimension);
    }
    limits
}
