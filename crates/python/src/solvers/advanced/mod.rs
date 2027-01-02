//! Exact optimization, certified homotopy, and advanced differential-equation bindings.

mod convex;
mod discrete_optimization;
mod dynamics;
mod greens;
mod homotopy;
mod integral_equations;
mod polyhedra;
mod symbols;
mod tropical;
mod variational;

use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    convex::register(module)?;
    polyhedra::register(module)?;
    discrete_optimization::register(module)?;
    tropical::register(module)?;
    dynamics::register(module)?;
    greens::register(module)?;
    variational::register(module)?;
    symbols::register(module)?;
    integral_equations::register(module)?;
    homotopy::register(module)?;
    Ok(())
}
