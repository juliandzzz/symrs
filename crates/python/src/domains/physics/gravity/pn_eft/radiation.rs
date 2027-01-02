//! Cartesian STF multipole algebra and gravitational-wave energy flux.

use std::collections::HashMap;

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs::Expr;
use symrs_gravity::pn_eft::radiation as gravity_radiation;
use symrs_gravity::pn_eft::radiation::MultipoleKind;

use crate::coerce::{self, Scalar};
use crate::core::PyExpr;
use crate::support::symrs_error;

/// Registers the radiation operators on the post-Newtonian EFT submodule.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMultipoleKind>()?;
    module.add_function(wrap_pyfunction!(stf_direction_component, module)?)?;
    module.add_function(wrap_pyfunction!(sphere_average_monomial, module)?)?;
    module.add_function(wrap_pyfunction!(sphere_average_stf_product, module)?)?;
    module.add_function(wrap_pyfunction!(contract_symmetric, module)?)?;
    module.add_function(wrap_pyfunction!(multipole_energy_coefficient, module)?)?;
    module.add_function(wrap_pyfunction!(multipole_energy_flux, module)?)?;
    module.add_function(wrap_pyfunction!(peters_mathews_circular_flux, module)?)?;
    module.add_function(wrap_pyfunction!(peters_mathews_eccentric_flux, module)?)?;
    module.add_function(wrap_pyfunction!(circular_relative_1pn_coefficient, module)?)?;
    module.add_function(wrap_pyfunction!(circular_energy_flux_1pn, module)?)?;
    Ok(())
}

/// Radiative moment family in the Cartesian STF convention.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "MultipoleKind",
    module = "symrs.gravity.pn_eft"
)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PyMultipoleKind {
    /// Mass-type radiative moment.
    Mass,
    /// Current-type radiative moment.
    Current,
}

impl From<PyMultipoleKind> for MultipoleKind {
    fn from(value: PyMultipoleKind) -> Self {
        match value {
            PyMultipoleKind::Mass => Self::Mass,
            PyMultipoleKind::Current => Self::Current,
        }
    }
}

/// Component of the homogeneous STF projection of `v` at the given power counts.
#[pyfunction]
fn stf_direction_component(
    py: Python<'_>,
    vector: [Scalar; 3],
    powers: [usize; 3],
) -> PyResult<PyExpr> {
    let vector = vector.map(|value| value.0);
    py.detach(|| gravity_radiation::stf_direction_component(&vector, powers))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Normalized sphere average of `n_x^a n_y^b n_z^c`.
#[pyfunction]
fn sphere_average_monomial(py: Python<'_>, powers: [usize; 3]) -> PyResult<Py<PyAny>> {
    let average = py
        .detach(|| gravity_radiation::sphere_average_monomial(powers))
        .map_err(symrs_error)?;
    coerce::fraction(py, &average)
}

/// Normalized sphere average of two specified STF components.
#[pyfunction]
fn sphere_average_stf_product(
    py: Python<'_>,
    left: [usize; 3],
    right: [usize; 3],
) -> PyResult<Py<PyAny>> {
    let average = py
        .detach(|| gravity_radiation::sphere_average_stf_product(left, right))
        .map_err(symrs_error)?;
    coerce::fraction(py, &average)
}

/// Full Cartesian contraction of two symmetric rank-`rank` tensors.
///
/// `left` and `right` are called exactly once for each component triple
/// `(nx, ny, nz)` with `nx + ny + nz == rank`, in ascending lexicographic order.
#[pyfunction]
fn contract_symmetric(
    py: Python<'_>,
    rank: usize,
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let left = component_map(left, rank)?;
    let right = component_map(right, rank)?;
    let expression = py.detach(|| {
        gravity_radiation::contract_symmetric(
            rank,
            |powers| left[&powers].clone(),
            |powers| right[&powers].clone(),
        )
    });
    Ok(PyExpr::from_expr(expression))
}

/// Exact coefficient of one outgoing energy-flux term at the given rank.
#[pyfunction]
fn multipole_energy_coefficient(
    py: Python<'_>,
    kind: PyMultipoleKind,
    rank: usize,
) -> PyResult<Py<PyAny>> {
    let kind = MultipoleKind::from(kind);
    let coefficient = py
        .detach(|| gravity_radiation::multipole_energy_coefficient(kind, rank))
        .map_err(symrs_error)?;
    coerce::fraction(py, &coefficient)
}

/// Contribution of a single radiative moment to the outgoing power.
///
/// `derivative` supplies the STF components of `dU_L/dt` (mass) or `dV_L/dt`
/// (current); it is called once per component triple of total rank in ascending
/// lexicographic order.
#[pyfunction]
fn multipole_energy_flux(
    py: Python<'_>,
    kind: PyMultipoleKind,
    rank: usize,
    derivative: &Bound<'_, PyAny>,
    gravitational_constant: Scalar,
    light_speed: Scalar,
) -> PyResult<PyExpr> {
    let kind = MultipoleKind::from(kind);
    if rank < 2 {
        return Err(symrs_error(
            gravity_radiation::RadiationError::NonRadiativeRank(rank),
        ));
    }
    let derivative = component_map(derivative, rank)?;
    py.detach(|| {
        gravity_radiation::multipole_energy_flux(
            kind,
            rank,
            |powers| derivative[&powers].clone(),
            &gravitational_constant.0,
            &light_speed.0,
        )
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

/// Newtonian circular binary luminosity `32 G^4 mu^2 M^3 / (5 c^5 r^5)`.
#[pyfunction]
fn peters_mathews_circular_flux(
    py: Python<'_>,
    gravitational_constant: Scalar,
    light_speed: Scalar,
    total_mass: Scalar,
    reduced_mass: Scalar,
    separation: Scalar,
) -> PyResult<PyExpr> {
    py.detach(|| {
        gravity_radiation::peters_mathews_circular_flux(
            &gravitational_constant.0,
            &light_speed.0,
            &total_mass.0,
            &reduced_mass.0,
            &separation.0,
        )
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

/// Orbit-averaged Newtonian luminosity of a bound eccentric Keplerian binary.
#[pyfunction]
fn peters_mathews_eccentric_flux(
    py: Python<'_>,
    gravitational_constant: Scalar,
    light_speed: Scalar,
    total_mass: Scalar,
    reduced_mass: Scalar,
    semi_major_axis: Scalar,
    eccentricity: Scalar,
) -> PyResult<PyExpr> {
    py.detach(|| {
        gravity_radiation::peters_mathews_eccentric_flux(
            &gravitational_constant.0,
            &light_speed.0,
            &total_mass.0,
            &reduced_mass.0,
            &semi_major_axis.0,
            &eccentricity.0,
        )
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

/// Coefficient of `x` multiplying the leading circular luminosity.
#[pyfunction]
fn circular_relative_1pn_coefficient(py: Python<'_>, symmetric_mass_ratio: Scalar) -> PyExpr {
    PyExpr::from_expr(
        py.detach(|| gravity_radiation::circular_relative_1pn_coefficient(&symmetric_mass_ratio.0)),
    )
}

/// Outgoing luminosity of a circular, nonspinning compact binary through relative 1PN.
#[pyfunction]
fn circular_energy_flux_1pn(
    py: Python<'_>,
    gravitational_constant: Scalar,
    light_speed: Scalar,
    frequency_parameter: Scalar,
    symmetric_mass_ratio: Scalar,
) -> PyResult<PyExpr> {
    py.detach(|| {
        gravity_radiation::circular_energy_flux_1pn(
            &gravitational_constant.0,
            &light_speed.0,
            &frequency_parameter.0,
            &symmetric_mass_ratio.0,
        )
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

type Components = HashMap<[usize; 3], Expr>;

/// Evaluates a scalar callback once per symmetric triple of total rank.
fn component_map(source: &Bound<'_, PyAny>, rank: usize) -> PyResult<Components> {
    if !source.is_callable() {
        return Err(PyTypeError::new_err("component source must be callable"));
    }
    let mut components = Components::new();
    for x in 0..=rank {
        for y in 0..=rank - x {
            let powers = [x, y, rank - x - y];
            let scalar: Scalar = source
                .call1(((powers[0], powers[1], powers[2]),))?
                .extract()?;
            components.insert(powers, scalar.0);
        }
    }
    Ok(components)
}
