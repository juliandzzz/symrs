//! Native Python bindings for `symrs-logic`.

use pyo3::prelude::*;
use symrs_logic::{LogicError, LogicLimits};

use crate::coerce::register_submodule;
use crate::support::symrs_error;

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

#[pymethods]
impl PyLogicLimits {
    #[new]
    #[pyo3(signature = (*, max_steps=None, max_nodes=None, max_depth=None))]
    fn new(max_steps: Option<usize>, max_nodes: Option<usize>, max_depth: Option<usize>) -> Self {
        let defaults = LogicLimits::default();
        Self(LogicLimits {
            max_steps: max_steps.unwrap_or(defaults.max_steps),
            max_nodes: max_nodes.unwrap_or(defaults.max_nodes),
            max_depth: max_depth.unwrap_or(defaults.max_depth),
        })
    }

    /// Cumulative work budget.
    #[getter]
    fn max_steps(&self) -> usize {
        self.0.max_steps
    }

    /// Maximum size of an individual structure.
    #[getter]
    fn max_nodes(&self) -> usize {
        self.0.max_nodes
    }

    /// Maximum search or syntax depth.
    #[getter]
    fn max_depth(&self) -> usize {
        self.0.max_depth
    }

    fn __repr__(&self) -> String {
        format!(
            "LogicLimits(max_steps={}, max_nodes={}, max_depth={})",
            self.0.max_steps, self.0.max_nodes, self.0.max_depth
        )
    }
}

pub(in crate::domains::cs) fn limits(value: Option<&PyLogicLimits>) -> LogicLimits {
    value.map_or_else(LogicLimits::default, |value| value.0)
}

fn logic_error(error: LogicError) -> PyErr {
    symrs_error(error)
}
