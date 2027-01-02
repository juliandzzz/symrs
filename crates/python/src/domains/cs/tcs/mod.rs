//! Native Python bindings for `symrs-tcs`.

use pyo3::prelude::*;
use symrs::Polynomial;
use symrs_tcs::TcsLimits;

use crate::algebra::poly::PyPolynomial;
use crate::coerce::{self, register_submodule};

mod algebraic_complexity;
mod algorithms;
mod boolean;
mod graph;
mod interactive;
mod matroid;
mod proof_complexity;
mod spectral_geom;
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
    register_submodule(module, "symrs.tcs.spectral_geom", spectral_geom::register)?;
    register_submodule(module, "symrs.tcs.spectral_graph", spectral_graph::register)
}

/// Budgets for exact enumeration, matrix storage, and search.
///
/// Parameters
/// ----------
/// max_states : int or None, optional
///     Maximum explicit states, search nodes, or basis elements (default 65536).
/// max_matrix_entries : int or None, optional
///     Maximum stored scalar entries in a matrix or tableau (default 262144).
/// max_work : int or None, optional
///     Maximum operation-specific work units (default 16777216).
#[pyclass(name = "TcsLimits", frozen, module = "symrs.tcs")]
struct PyTcsLimits(TcsLimits);

crate::support::py_limits! {
    PyTcsLimits(TcsLimits);
    fields {
        /// Maximum number of explicit states, search nodes, or basis elements.
        max_states: usize,
        /// Maximum number of stored scalar entries in a matrix or tableau.
        max_matrix_entries: usize,
        /// Maximum number of operation-specific work units.
        max_work: usize,
    }
}

/// Extracts a first-class polynomial or an expression accepted by the algebraic front end.
fn read_polynomial(value: &Bound<'_, PyAny>) -> PyResult<Polynomial> {
    if let Ok(polynomial) = value.cast::<PyPolynomial>() {
        return Ok(polynomial.get().as_polynomial().clone());
    }
    coerce::polynomial(value)
}

fn read_polynomials(values: &Bound<'_, PyAny>) -> PyResult<Vec<Polynomial>> {
    coerce::items(values)?
        .map(|value| read_polynomial(&value?))
        .collect()
}

/// Wraps a native polynomial in the algebra namespace using its canonical ring.
fn write_polynomial(polynomial: Polynomial) -> PyResult<PyPolynomial> {
    let ring = polynomial.variables().to_vec();
    PyPolynomial::from_polynomial(polynomial, ring)
}
