//! Vorticity, helicities, and their local balance laws.

use symrs_core::Expr;

use crate::symbolic::{integer, normalize, ratio};

use super::geometry::{add, cross, dot, scale, sub};
use super::{FluidError, FluidState, Geometry, Vector, map_vector};

/// A local balance in the form `∂t density + div(flux) = source`.
#[derive(Clone, Debug)]
pub struct LocalBalance {
    /// Quantity per unit volume.
    pub density: Expr,
    /// Outward flux in physical components.
    pub flux: Vector,
    /// Local production rate (zero for a conservation law).
    pub source: Expr,
}

impl LocalBalance {
    /// Compute `∂t density + div(flux) − source` on the supplied chart.
    ///
    /// # Errors
    /// Propagates unsupported symbolic differentiation.
    pub fn residual(&self, geometry: &Geometry) -> Result<Expr, FluidError> {
        Ok(normalize(
            &(geometry.time_derivative(&self.density)? + geometry.divergence(&self.flux)?
                - &self.source),
        )?)
    }
}

/// Euler vorticity residual, including `curl(∇p/ρ)` (baroclinic term).
///
/// For unforced inviscid flow, divide the momentum equation by density before
/// taking the curl. The pressure term vanishes locally in a barotrope or at
/// constant density.
///
/// # Errors
/// Rejects known nonphysical material values, violated constancy requirements,
/// or unsupported symbolic operations.
pub fn vorticity_residual(
    geometry: &Geometry,
    state: FluidState<'_>,
) -> Result<Vector, FluidError> {
    let pressure = state.pressure(geometry)?;
    let omega = geometry.curl(state.velocity)?;
    let pressure_acceleration = scale(&state.density.pow_i64(-1)?, &geometry.gradient(pressure)?);
    let transport = geometry.curl(&cross(state.velocity, &omega))?;
    let pressure_curl = geometry.curl(&pressure_acceleration)?;
    Ok(map_vector(
        &add(&sub(&geometry.dt(&omega)?, &transport), &pressure_curl),
        normalize,
    )?)
}

/// Kinetic helicity density `u · curl(u)`.
///
/// # Errors
/// Propagates unsupported symbolic differentiation.
pub fn kinetic_helicity(geometry: &Geometry, velocity: &Vector) -> Result<Expr, FluidError> {
    Ok(dot(velocity, &geometry.curl(velocity)?))
}

/// Local kinetic helicity conservation for unforced inviscid flow with
/// `∇h = ∇p/ρ`, e.g. barotropic flow or constant-density Euler with `h = p/ρ`.
///
/// The flux is `(u · ω)u + (h − |u|²/2)ω`. A global invariant also requires
/// vanishing net boundary flux (e.g. a periodic domain).
///
/// # Errors
/// Propagates unsupported symbolic differentiation.
pub fn kinetic_helicity_balance(
    geometry: &Geometry,
    velocity: &Vector,
    specific_enthalpy: &Expr,
) -> Result<LocalBalance, FluidError> {
    let omega = geometry.curl(velocity)?;
    Ok(helicity_transport(velocity, &omega, specific_enthalpy))
}

/// Cross helicity density `u · B` in unscaled magnetic units.
pub fn cross_helicity(velocity: &Vector, magnetic: &Vector) -> Expr {
    dot(velocity, magnetic)
}

/// Local cross helicity conservation for ideal, inviscid MHD with `div(B)=0`
/// and `∇h = ∇p/ρ` (in particular, a barotrope or constant density).
///
/// The flux is `(u · B)u + (h − |u|²/2)B`. A global invariant also requires
/// vanishing net boundary flux.
pub fn cross_helicity_balance(
    velocity: &Vector,
    magnetic: &Vector,
    specific_enthalpy: &Expr,
) -> LocalBalance {
    helicity_transport(velocity, magnetic, specific_enthalpy)
}

/// Magnetic helicity density `A · B` in the supplied gauge, with `B = curl(A)`.
pub fn magnetic_helicity(potential: &Vector, magnetic: &Vector) -> Expr {
    dot(potential, magnetic)
}

/// Magnetic helicity balance determined by explicit vector potential `A` and
/// scalar electric potential `Φ` in the same gauge.
///
/// Builds `B = curl(A)` and `E = −∂t A − ∇Φ`; density is `A · B`, flux is
/// `ΦB + E × A`, and source is `−2 E · B`. Ideal Ohm's law makes the source
/// vanish. Gauge invariance under single-valued gauge changes requires suitable
/// boundary conditions (e.g. `B · n = 0` on a bounded domain). Conservation
/// also requires zero net boundary flux. This is not relative helicity.
///
/// # Errors
/// Propagates unsupported symbolic differentiation.
pub fn magnetic_helicity_balance(
    geometry: &Geometry,
    potential: &Vector,
    scalar_potential: &Expr,
) -> Result<LocalBalance, FluidError> {
    let magnetic = geometry.curl(potential)?;
    let electric = sub(
        &scale(&integer(-1), &geometry.dt(potential)?),
        &geometry.gradient(scalar_potential)?,
    );
    Ok(LocalBalance {
        density: magnetic_helicity(potential, &magnetic),
        flux: add(
            &scale(scalar_potential, &magnetic),
            &cross(&electric, potential),
        ),
        source: -2 * dot(&electric, &magnetic),
    })
}

fn helicity_transport(velocity: &Vector, field: &Vector, enthalpy: &Expr) -> LocalBalance {
    let density = dot(velocity, field);
    let bernoulli = enthalpy - ratio(1, 2) * dot(velocity, velocity);
    LocalBalance {
        flux: add(&scale(&density, velocity), &scale(&bernoulli, field)),
        density,
        source: integer(0),
    }
}
