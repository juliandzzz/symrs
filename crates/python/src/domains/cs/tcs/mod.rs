//! Native Python bindings for `symrs-tcs`.

use pyo3::prelude::*;
use symrs_tcs::{TcsError, TcsLimits};

use crate::coerce::register_submodule;
use crate::support::symrs_error;

mod algebraic_complexity;
mod algorithms;
mod boolean;
mod graph;
mod interactive;
mod matroid;
mod proof_complexity;
mod spectral_graph;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyTcsLimits>()?;
    register_submodule(
        module,
        "symrs.tcs.algebraic_complexity",
        algebraic_complexity::register,
    )?;
    register_submodule(module, "symrs.tcs.algorithms", algorithms::register)?;
    register_submodule(module, "symrs.tcs.boolean", boolean::register)?;
    register_submodule(module, "symrs.tcs.graph", graph::register)?;
    register_submodule(module, "symrs.tcs.interactive", interactive::register)?;
    register_submodule(module, "symrs.tcs.matroid", matroid::register)?;
    register_submodule(
        module,
        "symrs.tcs.proof_complexity",
        proof_complexity::register,
    )?;
    register_submodule(module, "symrs.tcs.spectral_graph", spectral_graph::register)
}

/// Budgets for exact enumeration, dense matrices, and search.
///
/// Parameters
/// ----------
/// max_states : int or None, optional
///     Maximum explicit states, search nodes, or basis elements (default 65536).
/// max_matrix_entries : int or None, optional
///     Maximum scalar entries in a dense matrix or tableau (default 262144).
/// max_work : int or None, optional
///     Maximum operation-specific work units (default 16777216).
#[pyclass(name = "TcsLimits", frozen, module = "symrs.tcs")]
struct PyTcsLimits(TcsLimits);

#[pymethods]
impl PyTcsLimits {
    #[new]
    #[pyo3(signature = (*, max_states=None, max_matrix_entries=None, max_work=None))]
    fn new(
        max_states: Option<usize>,
        max_matrix_entries: Option<usize>,
        max_work: Option<usize>,
    ) -> Self {
        let defaults = TcsLimits::default();
        Self(TcsLimits {
            max_states: max_states.unwrap_or(defaults.max_states),
            max_matrix_entries: max_matrix_entries.unwrap_or(defaults.max_matrix_entries),
            max_work: max_work.unwrap_or(defaults.max_work),
        })
    }

    /// Maximum number of explicit states, search nodes, or basis elements.
    #[getter]
    fn max_states(&self) -> usize {
        self.0.max_states
    }

    /// Maximum number of scalar entries in a dense matrix or tableau.
    #[getter]
    fn max_matrix_entries(&self) -> usize {
        self.0.max_matrix_entries
    }

    /// Maximum number of operation-specific work units.
    #[getter]
    fn max_work(&self) -> usize {
        self.0.max_work
    }
}

fn limits_or_default(limits: Option<&PyTcsLimits>) -> TcsLimits {
    limits.map(|limits| limits.0).unwrap_or_default()
}

fn tcs_error(error: TcsError) -> PyErr {
    symrs_error(error)
}
