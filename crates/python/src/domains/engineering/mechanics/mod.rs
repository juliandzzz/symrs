//! Robotics kinematics/dynamics and DAE structural index reduction.

use pyo3::prelude::*;

mod dae;
mod dynamics;
mod kinematics;
mod urdf;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    dynamics::register(module)?;
    kinematics::register(module)?;
    dae::register(module)?;
    urdf::register(module)?;
    Ok(())
}
