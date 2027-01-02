//! Closed-form flow and MHD solutions.

use pyo3::prelude::*;
use symrs_continuum::fluids as f;

use super::Geometry;
use crate::coerce::{Scalar, expressions};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ExactFlow>()?;
    module.add_class::<ExactMhd>()?;
    module.add_function(wrap_pyfunction!(plane_poiseuille, module)?)?;
    module.add_function(wrap_pyfunction!(plane_couette, module)?)?;
    module.add_function(wrap_pyfunction!(taylor_green, module)?)?;
    module.add_function(wrap_pyfunction!(beltrami, module)?)?;
    module.add_function(wrap_pyfunction!(alfven_wave, module)?)?;
    Ok(())
}

/// The velocity and pressure fields of an exact constant-density solution.
#[pyclass(frozen, module = "symrs.continuum.fluids")]
struct ExactFlow(f::ExactFlow);

#[pymethods]
impl ExactFlow {
    #[getter]
    fn velocity(&self) -> Vec<PyExpr> {
        expressions(self.0.velocity.clone())
    }

    #[getter]
    fn pressure(&self) -> PyExpr {
        PyExpr::from_expr(self.0.pressure.clone())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\boldsymbol{{v}} &= {}\\ p &= {}\end{{aligned}}",
            super::vector_latex(&self.0.velocity),
            latex(&self.0.pressure)
        ))
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// The fluid and magnetic fields of an exact MHD solution.
#[pyclass(frozen, module = "symrs.continuum.fluids")]
struct ExactMhd(f::ExactMhd);

#[pymethods]
impl ExactMhd {
    #[getter]
    fn flow(&self) -> ExactFlow {
        ExactFlow(self.0.flow.clone())
    }

    #[getter]
    fn magnetic_field(&self) -> Vec<PyExpr> {
        expressions(self.0.magnetic_field.clone())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\boldsymbol{{v}} &= {}\\ p &= {}\\ \boldsymbol{{B}} &= {}\end{{aligned}}",
            super::vector_latex(&self.0.flow.velocity),
            latex(&self.0.flow.pressure),
            super::vector_latex(&self.0.magnetic_field)
        ))
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// Viscous flow driven by a constant pressure gradient between fixed walls.
#[pyfunction]
fn plane_poiseuille(
    geometry: &Geometry,
    half_width: Scalar,
    pressure_drop_per_length: Scalar,
    shear_viscosity: Scalar,
) -> PyResult<ExactFlow> {
    f::plane_poiseuille(
        &geometry.0,
        &half_width.0,
        &pressure_drop_per_length.0,
        &shear_viscosity.0,
    )
    .map(ExactFlow)
    .map_err(symrs_error)
}

/// Viscous shear flow between fixed and moving walls.
#[pyfunction]
fn plane_couette(geometry: &Geometry, gap: Scalar, wall_velocity: Scalar) -> PyResult<ExactFlow> {
    f::plane_couette(&geometry.0, &gap.0, &wall_velocity.0)
        .map(ExactFlow)
        .map_err(symrs_error)
}

/// Decaying two-dimensional Taylor–Green vortex.
#[pyfunction]
fn taylor_green(
    geometry: &Geometry,
    amplitude: Scalar,
    wavenumber: Scalar,
    density: Scalar,
    shear_viscosity: Scalar,
) -> PyResult<ExactFlow> {
    f::taylor_green(
        &geometry.0,
        &amplitude.0,
        &wavenumber.0,
        &density.0,
        &shear_viscosity.0,
    )
    .map(ExactFlow)
    .map_err(symrs_error)
}

/// Steady three-dimensional flow with vorticity parallel to velocity.
#[pyfunction]
fn beltrami(geometry: &Geometry, amplitude: Scalar, wavenumber: Scalar) -> PyResult<ExactFlow> {
    f::beltrami(&geometry.0, &amplitude.0, &wavenumber.0)
        .map(ExactFlow)
        .map_err(symrs_error)
}

/// Circularly polarized exact Alfvén wave along the Cartesian z axis.
#[pyfunction]
fn alfven_wave(
    geometry: &Geometry,
    amplitude: Scalar,
    guide_field: Scalar,
    density: Scalar,
    permeability: Scalar,
    wavenumber: Scalar,
) -> PyResult<ExactMhd> {
    let parameters = f::AlfvenParameters {
        amplitude: &amplitude.0,
        guide_field: &guide_field.0,
        density: &density.0,
        permeability: &permeability.0,
        wavenumber: &wavenumber.0,
    };
    f::alfven_wave(&geometry.0, parameters)
        .map(ExactMhd)
        .map_err(symrs_error)
}
