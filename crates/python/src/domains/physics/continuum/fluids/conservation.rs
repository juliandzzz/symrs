//! Vorticity and local helicity balances.

use pyo3::prelude::*;
use symrs_continuum::fluids as f;

use super::{FluidState, Geometry};
use crate::coerce::{Scalar, expressions};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<LocalBalance>()?;
    module.add_function(wrap_pyfunction!(vorticity_residual, module)?)?;
    module.add_function(wrap_pyfunction!(kinetic_helicity, module)?)?;
    module.add_function(wrap_pyfunction!(kinetic_helicity_balance, module)?)?;
    module.add_function(wrap_pyfunction!(cross_helicity, module)?)?;
    module.add_function(wrap_pyfunction!(cross_helicity_balance, module)?)?;
    module.add_function(wrap_pyfunction!(magnetic_helicity, module)?)?;
    module.add_function(wrap_pyfunction!(magnetic_helicity_balance, module)?)?;
    Ok(())
}

/// A local balance defined by time derivative of density plus divergence of flux minus source.
#[pyclass(frozen, module = "symrs.continuum.fluids")]
pub(super) struct LocalBalance(pub(super) f::LocalBalance);

#[pymethods]
impl LocalBalance {
    #[getter]
    fn density(&self) -> PyExpr {
        PyExpr::from_expr(self.0.density.clone())
    }

    #[getter]
    fn flux(&self) -> Vec<PyExpr> {
        expressions(self.0.flux.clone())
    }

    #[getter]
    fn source(&self) -> PyExpr {
        PyExpr::from_expr(self.0.source.clone())
    }

    fn residual(&self, geometry: &Geometry) -> PyResult<PyExpr> {
        self.0
            .residual(&geometry.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}q &= {}\\ \boldsymbol{{F}} &= {}\\ s &= {}\end{{aligned}}",
            latex(&self.0.density),
            super::vector_latex(&self.0.flux),
            latex(&self.0.source)
        ))
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// Curl of the inviscid momentum evolution equation.
#[pyfunction]
fn vorticity_residual(geometry: &Geometry, state: &FluidState) -> PyResult<Vec<PyExpr>> {
    f::vorticity_residual(&geometry.0, state.as_rust())
        .map(expressions)
        .map_err(symrs_error)
}

/// Velocity dotted with its vorticity.
#[pyfunction]
fn kinetic_helicity(geometry: &Geometry, velocity: [Scalar; 3]) -> PyResult<PyExpr> {
    f::kinetic_helicity(&geometry.0, &velocity.map(|x| x.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Local kinetic helicity balance for barotropic Euler flow.
#[pyfunction]
fn kinetic_helicity_balance(
    geometry: &Geometry,
    velocity: [Scalar; 3],
    specific_enthalpy: Scalar,
) -> PyResult<LocalBalance> {
    f::kinetic_helicity_balance(&geometry.0, &velocity.map(|x| x.0), &specific_enthalpy.0)
        .map(LocalBalance)
        .map_err(symrs_error)
}

/// Velocity dotted with the magnetic field.
#[pyfunction]
fn cross_helicity(velocity: [Scalar; 3], magnetic: [Scalar; 3]) -> PyExpr {
    PyExpr::from_expr(f::cross_helicity(
        &velocity.map(|x| x.0),
        &magnetic.map(|x| x.0),
    ))
}

/// Local cross helicity balance for ideal barotropic MHD.
#[pyfunction]
fn cross_helicity_balance(
    velocity: [Scalar; 3],
    magnetic: [Scalar; 3],
    specific_enthalpy: Scalar,
) -> LocalBalance {
    LocalBalance(f::cross_helicity_balance(
        &velocity.map(|x| x.0),
        &magnetic.map(|x| x.0),
        &specific_enthalpy.0,
    ))
}

/// Magnetic vector potential dotted with the magnetic field.
#[pyfunction]
fn magnetic_helicity(potential: [Scalar; 3], magnetic: [Scalar; 3]) -> PyExpr {
    PyExpr::from_expr(f::magnetic_helicity(
        &potential.map(|x| x.0),
        &magnetic.map(|x| x.0),
    ))
}

/// Local magnetic helicity balance expressed in terms of the potentials.
#[pyfunction]
fn magnetic_helicity_balance(
    geometry: &Geometry,
    potential: [Scalar; 3],
    scalar_potential: Scalar,
) -> PyResult<LocalBalance> {
    f::magnetic_helicity_balance(&geometry.0, &potential.map(|x| x.0), &scalar_potential.0)
        .map(LocalBalance)
        .map_err(symrs_error)
}
