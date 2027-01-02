//! Bindings for quantum optics, atomic and molecular physics, and classical optics.

use pyo3::prelude::*;
use symrs::Expr;

use crate::coerce::register_submodule;
use crate::core::latex::latex;

mod amo;
mod angular;
mod cavity;
mod gaussian;
mod integrals;
mod manybody;
mod mie;
mod molgraph;
mod optics;
mod paraxial;
mod polarization;
mod qoptics;
mod vibrational;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_submodule(module, "symrs.amo_optics.qoptics", register_qoptics)?;
    register_submodule(module, "symrs.amo_optics.amo", amo::register)?;
    register_submodule(module, "symrs.amo_optics.optics", optics::register)?;
    register_submodule(module, "symrs.amo_optics.manybody", manybody::register)?;
    register_submodule(
        module,
        "symrs.amo_optics.vibrational",
        vibrational::register,
    )?;
    register_submodule(module, "symrs.amo_optics.molgraph", molgraph::register)
}

fn register_qoptics(module: &Bound<'_, PyModule>) -> PyResult<()> {
    qoptics::register(module)?;
    gaussian::register(module)?;
    cavity::register(module)
}

fn complex_latex(real: &Expr, imaginary: &Expr) -> String {
    if imaginary.is_zero() {
        return latex(real);
    }
    let imaginary = format!(r"\mathrm{{i}}\left({}\right)", latex(imaginary));
    if real.is_zero() {
        imaginary
    } else {
        format!("{} + {imaginary}", latex(real))
    }
}
