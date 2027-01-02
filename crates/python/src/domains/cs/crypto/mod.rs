//! Exact, variable-time cryptography and coding theory bindings.

mod advanced_coding;
mod coding;
mod commitments;
mod curve;
mod extension;
mod groebner;
mod lattice;
mod r1cs;
mod ring;
mod table;

use pyo3::prelude::*;
use symrs_crypto::zk::WitnessMultiplicity;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<lattice::PyLatticeBasis>()?;
    module.add_class::<lattice::PySvpCertificate>()?;
    module.add_class::<lattice::PyCvpCertificate>()?;
    module.add_function(wrap_pyfunction!(lattice::lll_reduce, module)?)?;
    module.add_function(wrap_pyfunction!(lattice::bkz_reduce, module)?)?;
    module.add_function(wrap_pyfunction!(lattice::babai_nearest_plane, module)?)?;
    module.add_class::<extension::PyFiniteExtField>()?;
    module.add_class::<extension::PyExtFieldElem>()?;
    module.add_class::<groebner::PyBooleanGroebnerBasis>()?;
    module.add_class::<groebner::PyFqGroebnerBasis>()?;
    module.add_class::<ring::PyCyclotomicRing>()?;
    module.add_class::<curve::PyPrimeCurve>()?;
    module.add_class::<curve::PyPrimePoint>()?;
    module.add_class::<curve::PyExtensionCurve>()?;
    module.add_class::<curve::PyExtensionPoint>()?;
    module.add_class::<curve::PyVeluIsogeny>()?;
    module.add_class::<r1cs::PyR1csSystem>()?;
    module.add_class::<r1cs::PyQap>()?;
    table::register(module)?;
    module.add_class::<coding::PyLinearCode>()?;
    module.add_class::<coding::PyReedSolomonCode>()?;
    module.add_class::<coding::PyExtensionReedSolomonCode>()?;
    advanced_coding::register(module)?;
    commitments::register(module)?;
    Ok(())
}

fn witness_examples(result: WitnessMultiplicity) -> Vec<Vec<u64>> {
    match result {
        WitnessMultiplicity::NoWitness => Vec::new(),
        WitnessMultiplicity::Unique { witness } => vec![witness],
        WitnessMultiplicity::Underconstrained { first, second } => vec![first, second],
    }
}
