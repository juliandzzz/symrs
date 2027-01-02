//! Robotics kinematics/dynamics and DAE structural index reduction.

use pyo3::prelude::*;

mod dae;
mod dynamics;
mod kinematics;
mod lie;
mod urdf;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    dynamics::register(module)?;
    kinematics::register(module)?;
    module.add_class::<lie::LieGroup>()?;
    dae::register(module)?;
    urdf::register(module)?;
    Ok(())
}
