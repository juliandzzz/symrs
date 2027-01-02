//! Python bindings for the exact symbolic algebra kernel.

#![allow(clippy::mutable_key_type)] // Expr's hash cache is immutable in practice.

use pyo3::prelude::*;

mod algebra;
mod calculus;
mod coerce;
mod compute;
mod core;
mod diagnostics;
mod display;
mod domains;
#[path = "core/methods.rs"]
mod expression_api;
mod math;
mod numerics;
mod solvers;
mod special;
mod support;
mod transform;

#[pymodule(name = "_symrs")]
fn symrs(module: &Bound<'_, PyModule>) -> PyResult<()> {
    diagnostics::init_from_env();
    support::cancel::register(module)?;
    core::register(module)?;
    expression_api::register(module)?;
    algebra::register(module)?;
    calculus::register(module)?;
    transform::register(module)?;
    solvers::register(module)?;
    special::register(module)?;
    numerics::register(module)?;
    math::register(module)?;
    domains::register(module)?;
    compute::register(module)?;
    diagnostics::register(module)?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))
}
