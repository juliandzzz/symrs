//! Exact ordered-real formulas, cylindrical decomposition, and Wu proofs.

use pyo3::prelude::*;
use symrs::real_geometry::CadLimits;

mod cad;
mod certificates;
mod formula;
mod parametric_lp;
mod sample;

pub(crate) use formula::PyRealFormula;
pub(super) use parametric_lp::register as register_parametric_lp;
pub(crate) use sample::{PyRealAlgebraic, PyRealDecision};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRealFormula>()?;
    module.add_class::<RealGeometryLimits>()?;
    module.add_function(wrap_pyfunction!(decide_real_sentence, module)?)?;
    module.add_function(wrap_pyfunction!(eliminate_quantifiers, module)?)?;
    cad::register(module)?;
    certificates::register(module)?;
    sample::register(module)
}

/// Decide a closed real formula, optionally returning a witness or counterexample path.
#[pyfunction]
#[pyo3(signature = (formula, *, max_cells=None, max_steps=None, max_sylvester_dimension=None, limits=None))]
fn decide_real_sentence(
    py: Python<'_>,
    formula: &PyRealFormula,
    max_cells: Option<usize>,
    max_steps: Option<usize>,
    max_sylvester_dimension: Option<usize>,
    limits: Option<&RealGeometryLimits>,
) -> PyResult<PyRealDecision> {
    formula.decide(py, max_cells, max_steps, max_sylvester_dimension, limits)
}

/// Return an equivalent quantifier-free formula over the real numbers.
#[pyfunction]
#[pyo3(signature = (formula, *, max_cells=None, max_steps=None, max_sylvester_dimension=None, limits=None))]
fn eliminate_quantifiers(
    py: Python<'_>,
    formula: &PyRealFormula,
    max_cells: Option<usize>,
    max_steps: Option<usize>,
    max_sylvester_dimension: Option<usize>,
    limits: Option<&RealGeometryLimits>,
) -> PyResult<PyRealFormula> {
    formula.eliminate_quantifiers(py, max_cells, max_steps, max_sylvester_dimension, limits)
}

fn build_cad_limits(
    max_cells: Option<usize>,
    max_steps: Option<usize>,
    max_sylvester_dimension: Option<usize>,
    limits: Option<&RealGeometryLimits>,
) -> CadLimits {
    let mut limits = RealGeometryLimits::native(limits);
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

/// Per-operation CAD and real QE budgets. Omitted values use the native defaults.
#[pyclass(frozen, module = "symrs.real_geometry")]
pub(crate) struct RealGeometryLimits(pub(crate) CadLimits);

crate::support::py_limits! {
    RealGeometryLimits(CadLimits);
    keywords {
        max_cells: Option<usize> = None,
        max_steps: Option<usize> = None,
        max_sylvester_dimension: Option<usize> = None,
        max_variables: Option<usize> = None,
        max_input_terms: Option<usize> = None,
        max_intermediate_terms: Option<usize> = None,
        max_degree: Option<usize> = None,
        max_coefficient_bits: Option<u64> = None,
        max_polynomial_steps: Option<usize> = None,
        max_root_intervals: Option<usize> = None,
        max_refinements: Option<usize> = None,
    } => {
        let mut cad = build_cad_limits(max_cells, max_steps, max_sylvester_dimension, None);
        if let Some(max_variables) = max_variables {
            cad = cad.with_max_variables(max_variables);
        }
        let mut elimination = cad.elimination_limits();
        let mut algebraic = cad.real_algebraic_limits();
        elimination.max_input_terms = max_input_terms.unwrap_or(elimination.max_input_terms);
        elimination.max_intermediate_terms = max_intermediate_terms.unwrap_or(elimination.max_intermediate_terms);
        algebraic.max_degree = max_degree.unwrap_or(algebraic.max_degree);
        algebraic.max_coefficient_bits = max_coefficient_bits.unwrap_or(algebraic.max_coefficient_bits);
        algebraic.max_polynomial_steps = max_polynomial_steps.unwrap_or(algebraic.max_polynomial_steps);
        algebraic.max_root_intervals = max_root_intervals.unwrap_or(algebraic.max_root_intervals);
        algebraic.max_refinements = max_refinements.unwrap_or(algebraic.max_refinements);
        Self(
            cad.with_elimination_limits(elimination)
                .with_real_algebraic_limits(algebraic),
        )
    }
    html("RealGeometryLimits", "Exact CAD and quantifier elimination") |limits| {
        "Cells" => limits.max_cells(),
        "Variables" => limits.max_variables(),
        "Steps" => limits.max_steps(),
        "Sylvester dimension" => limits.elimination_limits().max_sylvester_dimension,
        "Intermediate terms" => limits.elimination_limits().max_intermediate_terms,
        "Degree" => limits.real_algebraic_limits().max_degree,
        "Coefficient bits" => limits.real_algebraic_limits().max_coefficient_bits,
    }
}
