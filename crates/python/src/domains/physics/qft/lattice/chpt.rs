//! Exact one-loop finite-volume pion observables.

use pyo3::prelude::*;
use symrs_qft::lattice::finite_volume::chpt::{self, Su3PionLecs};

use crate::core::expr::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(chpt_su2_pion_nlo, module)?)?;
    module.add_function(wrap_pyfunction!(chpt_su3_pion_nlo, module)?)?;
    module.add_function(wrap_pyfunction!(chpt_shape_g1, module)?)
}

/// Return the exact NLO SU(2) pair (M_pi^2, F_pi).
/// Use F_pi ≈ 92 MeV normalization and strictly positive LO mass,
/// decay constant and squared chiral scales. If box_length is set,
/// include the periodic cubic spatial-box correction in the p regime.
#[pyfunction(signature = (mass_squared, decay_constant, lambda3_squared, lambda4_squared, *, box_length=None))]
fn chpt_su2_pion_nlo(
    mass_squared: &Bound<'_, PyAny>,
    decay_constant: &Bound<'_, PyAny>,
    lambda3_squared: &Bound<'_, PyAny>,
    lambda4_squared: &Bound<'_, PyAny>,
    box_length: Option<&Bound<'_, PyAny>>,
) -> PyResult<(PyExpr, PyExpr)> {
    let coerce = PyExpr::coerce_expr;
    let (mass, f, l3, l4) = (
        coerce(mass_squared)?,
        coerce(decay_constant)?,
        coerce(lambda3_squared)?,
        coerce(lambda4_squared)?,
    );
    let volume = box_length.map(coerce).transpose()?;
    chpt::su2_pion_nlo(&mass, &f, &l3, &l4, volume.as_ref())
        .map(|(mass, decay)| (PyExpr::from_expr(mass), PyExpr::from_expr(decay)))
        .map_err(symrs_error)
}

/// Return the exact NLO SU(3) pair (M_pi^2, F_pi).
/// The eta mass obeys the LO Gell-Mann–Okubo relation. Supply the tuple
/// (L_4^r, L_5^r, L_6^r, L_8^r) renormalized at scale_squared = mu^2.
/// Optional box_length adds the periodic cubic p-regime correction.
#[pyfunction(signature = (pion_mass_squared, kaon_mass_squared, decay_constant, scale_squared, low_energy_constants, *, box_length=None))]
fn chpt_su3_pion_nlo(
    pion_mass_squared: &Bound<'_, PyAny>,
    kaon_mass_squared: &Bound<'_, PyAny>,
    decay_constant: &Bound<'_, PyAny>,
    scale_squared: &Bound<'_, PyAny>,
    low_energy_constants: [Bound<'_, PyAny>; 4],
    box_length: Option<&Bound<'_, PyAny>>,
) -> PyResult<(PyExpr, PyExpr)> {
    let coerce = PyExpr::coerce_expr;
    let [l4, l5, l6, l8] = low_energy_constants;
    let lecs = Su3PionLecs::new(coerce(&l4)?, coerce(&l5)?, coerce(&l6)?, coerce(&l8)?);
    let volume = box_length.map(coerce).transpose()?;
    chpt::su3_pion_nlo(
        &coerce(pion_mass_squared)?,
        &coerce(kaon_mass_squared)?,
        &coerce(decay_constant)?,
        &coerce(scale_squared)?,
        &lecs,
        volume.as_ref(),
    )
    .map(|(mass, decay)| (PyExpr::from_expr(mass), PyExpr::from_expr(decay)))
    .map_err(symrs_error)
}

/// Return the formal cubic-box ChPT shape g1(lambda), or its exact BesselK
/// sum over nonzero integer vectors with squared norm at most squared_radius.
/// The optional cutoff is in 1..=1024 and is not an error certificate.
#[pyfunction(signature = (mass_times_length, *, squared_radius=None))]
fn chpt_shape_g1(
    py: Python<'_>,
    mass_times_length: &Bound<'_, PyAny>,
    squared_radius: Option<u16>,
) -> PyResult<PyExpr> {
    let lambda = PyExpr::coerce_expr(mass_times_length)?;
    py.detach(|| chpt::shape_g1(&lambda, squared_radius))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}
