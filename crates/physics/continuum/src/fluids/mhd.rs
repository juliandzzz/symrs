//! Inviscid ideal and resistive magnetohydrodynamics.

use symrs_core::Expr;

use crate::symbolic::{integer, normalize, ratio};

use super::conservation::LocalBalance;
use super::geometry::{add, cross, dot, scale};
use super::hydrodynamics::{FluidResiduals, FluidState, PressureLaw, Stress, assemble_residuals};
use super::{FluidError, Geometry, Vector, map_vector, nonnegative, positive};

/// Ohm law in the form `E = −u × B + η_m curl(B)`.
#[derive(Clone, Copy, Debug)]
pub enum MagneticTransport<'a> {
    /// Ideal flux freezing (`η_m = 0`).
    Ideal,
    /// Magnetic diffusivity `η_m` (units length²/time); electrical resistivity
    /// is `μ₀ η_m`. Nonconstant diffusivity remains inside the induction curl.
    Resistive {
        /// Nonnegative magnetic diffusivity.
        diffusivity: &'a Expr,
    },
}

/// Fluid, induction, and magnetic divergence residuals.
#[derive(Clone, Debug)]
pub struct MhdResiduals {
    /// Fluid equations including Lorentz force and, for ideal gas, Ohmic heating.
    pub fluid: FluidResiduals,
    /// Faraday residual `∂t B + curl(E)`.
    pub induction: Vector,
    /// No magnetic monopoles: `div(B)`.
    pub magnetic_divergence: Expr,
}

/// Nonrelativistic single-fluid MHD with constant scalar permeability, no
/// viscosity, body force, heat conduction, Hall current, or displacement current.
///
/// # Errors
/// Rejects known nonphysical material values, violated constancy requirements,
/// or unsupported symbolic operations.
pub fn mhd_residuals(
    geometry: &Geometry,
    state: FluidState<'_>,
    magnetic_field: &Vector,
    permeability: &Expr,
    transport: MagneticTransport<'_>,
) -> Result<MhdResiduals, FluidError> {
    assemble_mhd_residuals(
        geometry,
        state,
        magnetic_field,
        permeability,
        transport,
        normalize,
    )
}

pub(super) fn assemble_mhd_residuals(
    geometry: &Geometry,
    state: FluidState<'_>,
    magnetic_field: &Vector,
    permeability: &Expr,
    transport: MagneticTransport<'_>,
    resolve: impl Fn(&Expr) -> Result<Expr, crate::NormalizationError>,
) -> Result<MhdResiduals, FluidError> {
    let em = electromagnetic_terms(
        geometry,
        state.velocity,
        magnetic_field,
        permeability,
        transport,
    )?;
    let force = cross(&em.current, magnetic_field);
    let induction = add(&geometry.dt(magnetic_field)?, &geometry.curl(&em.electric)?);
    Ok(MhdResiduals {
        fluid: assemble_residuals(
            geometry,
            state,
            Stress::Inviscid,
            Some((&force, &em.joule_heating)),
            &resolve,
        )?,
        induction: map_vector(&induction, &resolve)?,
        magnetic_divergence: resolve(&geometry.divergence(magnetic_field)?)?,
    })
}

impl MhdResiduals {
    /// True if every equation is zero after the supported exact normalizations.
    pub fn is_zero(&self) -> bool {
        self.fluid.is_zero()
            && self.induction.iter().all(Expr::is_zero)
            && self.magnetic_divergence.is_zero()
    }
}

/// Total (kinetic + internal + magnetic) energy conservation of an ideal-gas
/// MHD solution, including Poynting flux and conversion of resistive losses to heat.
///
/// The flux is `(K + e + p)u + E × B / μ₀`, with `e = p/(γ−1)`.
/// Requires the equations in [`mhd_residuals`] and a zero net boundary flux for
/// global conservation. It is not the energy of an unclosed barotropic model.
///
/// # Errors
/// Rejects any non-ideal-gas closure, known nonphysical coefficient, violated
/// constancy requirement, or unsupported symbolic operation.
pub fn ideal_gas_mhd_energy_balance(
    geometry: &Geometry,
    state: FluidState<'_>,
    magnetic_field: &Vector,
    permeability: &Expr,
    transport: MagneticTransport<'_>,
) -> Result<LocalBalance, FluidError> {
    let PressureLaw::IdealGas { gamma, .. } = state.pressure_law else {
        return Err(FluidError::RequiredIdealGasClosure);
    };
    let pressure = state.pressure(geometry)?;
    let em = electromagnetic_terms(
        geometry,
        state.velocity,
        magnetic_field,
        permeability,
        transport,
    )?;
    let u = state.velocity;
    let kinetic = ratio(1, 2) * state.density * dot(u, u);
    let internal = pressure.div(&(gamma - 1))?;
    let magnetic = (ratio(1, 2) * dot(magnetic_field, magnetic_field)).div(permeability)?;
    let flux = add(
        &scale(&(&kinetic + &internal + pressure), u),
        &scale(
            &permeability.pow_i64(-1)?,
            &cross(&em.electric, magnetic_field),
        ),
    );
    Ok(LocalBalance {
        density: kinetic + internal + magnetic,
        flux,
        source: integer(0),
    })
}

struct ElectromagneticTerms {
    current: Vector,
    electric: Vector,
    joule_heating: Expr,
}

fn electromagnetic_terms(
    geometry: &Geometry,
    velocity: &Vector,
    magnetic_field: &Vector,
    permeability: &Expr,
    transport: MagneticTransport<'_>,
) -> Result<ElectromagneticTerms, FluidError> {
    geometry.constant(permeability, "magnetic permeability")?;
    positive(permeability, "magnetic permeability")?;
    let curl_b = geometry.curl(magnetic_field)?;
    let current = scale(&permeability.pow_i64(-1)?, &curl_b);
    let ideal_electric = cross(magnetic_field, velocity);
    let (electric, joule_heating) = match transport {
        MagneticTransport::Ideal => (ideal_electric, integer(0)),
        MagneticTransport::Resistive { diffusivity } => {
            nonnegative(diffusivity, "magnetic diffusivity")?;
            let resistive_electric = scale(diffusivity, &curl_b);
            (
                add(&ideal_electric, &resistive_electric),
                dot(&current, &resistive_electric),
            )
        }
    };
    Ok(ElectromagneticTerms {
        current,
        electric,
        joule_heating,
    })
}
