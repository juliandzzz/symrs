//! Closed-form reference fields for symbolic residual checks.

use symrs::{cos, exp, sin};
use symrs_core::Expr;

use crate::symbolic::{integer, ratio};

use super::{FluidError, Geometry, Vector, nonnegative, nonzero, positive};

/// Velocity and pressure fields of an exact constant-density solution.
#[derive(Clone, Debug)]
pub struct ExactFlow {
    /// Physical velocity components.
    pub velocity: Vector,
    /// Mechanical pressure, up to a spatial constant.
    pub pressure: Expr,
}

/// Fluid and magnetic fields of an exact MHD solution.
#[derive(Clone, Debug)]
pub struct ExactMhd {
    /// Mechanical velocity and pressure.
    pub flow: ExactFlow,
    /// Physical magnetic induction components.
    pub magnetic_field: Vector,
}

/// Uniform parameters of a circularly polarized Alfvén wave in a static medium.
#[derive(Clone, Copy, Debug)]
pub struct AlfvenParameters<'a> {
    /// Nonzero signed transverse magnetic amplitude.
    pub amplitude: &'a Expr,
    /// Nonzero signed guide field along Cartesian `z`.
    pub guide_field: &'a Expr,
    /// Positive constant mass density.
    pub density: &'a Expr,
    /// Positive constant magnetic permeability.
    pub permeability: &'a Expr,
    /// Nonzero axial wave number.
    pub wavenumber: &'a Expr,
}

/// Plane Poiseuille flow in `−h ≤ y ≤ h`, with stationary no-slip walls.
/// Pressure is `−G x` for driving pressure drop per length `G`, and dynamic
/// viscosity `μ` gives `uₓ = G(h² − y²)/(2μ)`. Density can be any positive constant.
///
/// # Errors
/// Requires Cartesian geometry, constant parameters, positive `h` and `μ`,
/// and nonzero `G` whenever those signs and zero tests are decidable.
pub fn plane_poiseuille(
    geometry: &Geometry,
    half_width: &Expr,
    pressure_drop_per_length: &Expr,
    shear_viscosity: &Expr,
) -> Result<ExactFlow, FluidError> {
    let [x, y] = geometry.xy()?;
    constant_parameters(
        geometry,
        [
            (half_width, "half width"),
            (pressure_drop_per_length, "pressure drop per length"),
            (shear_viscosity, "dynamic shear viscosity"),
        ],
    )?;
    positive(half_width, "half width")?;
    positive(shear_viscosity, "dynamic shear viscosity")?;
    nonzero(pressure_drop_per_length, "pressure drop per length")?;
    let profile = pressure_drop_per_length * ((half_width * half_width) - (&y * &y));
    Ok(ExactFlow {
        velocity: [profile.div(&(2 * shear_viscosity))?, integer(0), integer(0)],
        pressure: -pressure_drop_per_length * x,
    })
}

/// Plane Couette flow on `0 ≤ y ≤ h`, with no-slip velocities `0` and `U`
/// on the two walls. This solution has uniform pressure and `uₓ = Uy/h`.
///
/// # Errors
/// Requires Cartesian geometry, constant parameters, positive `h`, and nonzero `U`.
pub fn plane_couette(
    geometry: &Geometry,
    gap: &Expr,
    wall_velocity: &Expr,
) -> Result<ExactFlow, FluidError> {
    let [_, y] = geometry.xy()?;
    constant_parameters(
        geometry,
        [(gap, "wall separation"), (wall_velocity, "wall velocity")],
    )?;
    positive(gap, "wall separation")?;
    nonzero(wall_velocity, "wall velocity")?;
    Ok(ExactFlow {
        velocity: [(wall_velocity * y).div(gap)?, integer(0), integer(0)],
        pressure: integer(0),
    })
}

/// Planar Taylor–Green vortex with equal wave numbers and velocity envelope
/// `A exp(−2 μ k² t/ρ)`. `μ` is dynamic viscosity; it may be zero for Euler.
///
/// # Errors
/// Requires Cartesian geometry and constant material and wave parameters;
/// rejects identifiable invalid physical values.
pub fn taylor_green(
    geometry: &Geometry,
    amplitude: &Expr,
    wavenumber: &Expr,
    density: &Expr,
    shear_viscosity: &Expr,
) -> Result<ExactFlow, FluidError> {
    let [x, y] = geometry.xy()?;
    constant_parameters(
        geometry,
        [
            (amplitude, "velocity amplitude"),
            (wavenumber, "wave number"),
            (density, "mass density"),
            (shear_viscosity, "dynamic shear viscosity"),
        ],
    )?;
    nonzero(amplitude, "velocity amplitude")?;
    nonzero(wavenumber, "wave number")?;
    positive(density, "mass density")?;
    nonnegative(shear_viscosity, "dynamic shear viscosity")?;
    let envelope = amplitude
        * exp((-2 * shear_viscosity * wavenumber * wavenumber * geometry.time()).div(density)?);
    let kx = wavenumber * x;
    let ky = wavenumber * y;
    let (cx, cy) = (cos(&kx), cos(&ky));
    Ok(ExactFlow {
        velocity: [
            &envelope * sin(kx) * &cy,
            -&envelope * &cx * sin(ky),
            integer(0),
        ],
        pressure: ratio(1, 2) * density * &envelope * &envelope * ((&cx * &cx) + (&cy * &cy)),
    })
}

/// Steady Cartesian Beltrami wave `(A sin(kz), A cos(kz), 0)` with
/// `curl(u) = k u`, constant kinetic energy, and spatially constant Euler pressure.
///
/// # Errors
/// Requires three-dimensional Cartesian geometry and constant nonzero `A` and `k`.
pub fn beltrami(
    geometry: &Geometry,
    amplitude: &Expr,
    wavenumber: &Expr,
) -> Result<ExactFlow, FluidError> {
    let [_, _, z] = geometry.xyz()?;
    constant_parameters(
        geometry,
        [
            (amplitude, "velocity amplitude"),
            (wavenumber, "wave number"),
        ],
    )?;
    nonzero(amplitude, "velocity amplitude")?;
    nonzero(wavenumber, "wave number")?;
    let phase = wavenumber * z;
    Ok(ExactFlow {
        velocity: [amplitude * sin(&phase), amplitude * cos(phase), integer(0)],
        pressure: integer(0),
    })
}

/// Exact finite-amplitude circular Alfvén wave in ideal, incompressible MHD.
/// The guide field is `B₀ e_z`, `B⊥` depends on `k(z − v_A t)`,
/// `u = −B⊥/sqrt(μ₀ρ)`, and `v_A = B₀/sqrt(μ₀ρ)` is a signed velocity.
/// Its gas and total pressure are spatial constants.
///
/// # Errors
/// Requires three-dimensional Cartesian geometry, constant parameters, known
/// positive `μ₀` and `ρ` and nonzero amplitude, wave number, and guide field.
pub fn alfven_wave(
    geometry: &Geometry,
    parameters: AlfvenParameters<'_>,
) -> Result<ExactMhd, FluidError> {
    let [_, _, z] = geometry.xyz()?;
    let AlfvenParameters {
        amplitude,
        guide_field,
        density,
        permeability,
        wavenumber,
    } = parameters;
    constant_parameters(
        geometry,
        [
            (amplitude, "magnetic amplitude"),
            (guide_field, "guide field"),
            (density, "mass density"),
            (permeability, "magnetic permeability"),
            (wavenumber, "wave number"),
        ],
    )?;
    nonzero(amplitude, "magnetic amplitude")?;
    nonzero(guide_field, "guide field")?;
    nonzero(wavenumber, "wave number")?;
    positive(density, "mass density")?;
    positive(permeability, "magnetic permeability")?;
    let inverse_scale = Expr::pow_rational(
        permeability * density,
        num_rational::BigRational::new((-1).into(), 2.into()),
    )?;
    let phase = wavenumber * (z - guide_field * &inverse_scale * geometry.time());
    let bx = amplitude * cos(&phase);
    let by = amplitude * sin(phase);
    let flow = ExactFlow {
        velocity: [-&bx * &inverse_scale, -&by * &inverse_scale, integer(0)],
        pressure: integer(0),
    };
    Ok(ExactMhd {
        flow,
        magnetic_field: [bx, by, guide_field.clone()],
    })
}

fn constant_parameters<const N: usize>(
    geometry: &Geometry,
    parameters: [(&Expr, &'static str); N],
) -> Result<(), FluidError> {
    for (value, name) in parameters {
        geometry.constant(value, name)?;
    }
    Ok(())
}
