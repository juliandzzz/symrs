//! Python bindings for the symrs-hep exact HEP algebra.

pub(crate) mod amplitude;
pub(crate) mod color;
pub(crate) mod dirac;
mod elliptic;
mod flow;
pub(crate) mod graph;
mod hyperlog;
pub(crate) mod ibp;
pub(crate) mod kinematics;
mod loop_integrals;
pub(crate) mod model;
mod phase_space;
mod renormalization;
mod spinor;

use pyo3::prelude::*;
use pyo3::types::PyModule;

/// Registers the hep submodule on the extension module.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let hep = PyModule::new(module.py(), "symrs.hep")?;
    dirac::register(&hep)?;
    kinematics::register(&hep)?;
    color::register(&hep)?;
    ibp::register(&hep)?;
    loop_integrals::register(&hep)?;
    hep.add_class::<graph::PyFeynmanGraph>()?;
    hep.add_class::<graph::PySymanzikPolynomials>()?;
    hep.add_function(wrap_pyfunction!(
        graph::analyze_graph_linear_reducibility,
        &hep
    )?)?;
    hep.add_function(wrap_pyfunction!(graph::integrate_graph_period, &hep)?)?;
    model::register(&hep)?;
    hep.add_function(wrap_pyfunction!(amplitude::tree_amplitude_squared, &hep)?)?;
    renormalization::register(&hep)?;
    elliptic::register(&hep)?;
    amplitude::register(&hep)?;
    flow::register(&hep)?;
    hyperlog::register(&hep)?;
    spinor::register(&hep)?;
    phase_space::register(&hep)?;
    hep.add(
        "__doc__",
        "High-energy physics algebra, loop-integral reduction/evaluation, spinor-helicity, sector decomposition, and phase-space integration.",
    )?;
    module.add_submodule(&hep)?;
    Ok(())
}

/// Converts an exact rational to a Python `fractions.Fraction`.
pub(crate) fn rational_object(
    py: Python<'_>,
    value: &num_rational::BigRational,
) -> PyResult<Py<PyAny>> {
    let fraction = py.import("fractions")?.getattr("Fraction")?;
    let numerator: num_bigint::BigInt = value.numer().clone();
    let denominator: num_bigint::BigInt = value.denom().clone();
    Ok(fraction.call1((numerator, denominator))?.unbind())
}
