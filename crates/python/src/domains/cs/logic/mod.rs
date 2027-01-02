//! Native Python bindings for `symrs-logic`.

use pyo3::prelude::*;
use symrs_logic::LogicLimits;

use crate::coerce::register_submodule;

mod automata;
mod cfg;
mod fol;
mod lambda_calc;
mod qe;

pub(crate) use qe::PyPresburgerFormula;
mod rewriting;
mod sequent;
mod temporal;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLogicLimits>()?;
    register_submodule(module, "symrs.logic.automata", automata::register)?;
    register_submodule(module, "symrs.logic.lambda_calc", lambda_calc::register)?;
    register_submodule(module, "symrs.logic.qe", qe::register)?;
    register_submodule(module, "symrs.logic.rewriting", rewriting::register)?;
    register_submodule(module, "symrs.logic.cfg", cfg::register)?;
    register_submodule(module, "symrs.logic.fol", fol::register)?;
    register_submodule(module, "symrs.logic.temporal", temporal::register)?;
    register_submodule(module, "symrs.logic.sequent", sequent::register)
}

/// Resource budget for a single logic operation.
///
/// Parameters
/// ----------
/// max_steps : int, optional
///     Cumulative work budget (default 1,000,000).
/// max_nodes : int, optional
///     Maximum size of an individual structure (default 100,000).
/// max_depth : int, optional
///     Maximum search or syntax depth (default 128). Recursive algorithms
///     also impose an implementation ceiling of 128.
#[pyclass(frozen, eq, name = "LogicLimits", module = "symrs.logic")]
#[derive(PartialEq, Eq)]
pub(in crate::domains::cs) struct PyLogicLimits(LogicLimits);

crate::support::py_limits! {
    PyLogicLimits(LogicLimits);
    fields {
        /// Cumulative work budget.
        max_steps: usize,
        /// Maximum size of an individual structure.
        max_nodes: usize,
        /// Maximum search or syntax depth.
        max_depth: usize,
    }
}

#[pymethods]
impl PyLogicLimits {
    fn __repr__(&self) -> String {
        format!(
            "LogicLimits(max_steps={}, max_nodes={}, max_depth={})",
            self.0.max_steps, self.0.max_nodes, self.0.max_depth
        )
    }
}
