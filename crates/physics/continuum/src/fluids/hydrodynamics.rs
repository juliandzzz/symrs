//! Hydrodynamic momentum, continuity and constitutive pressure residuals.

use std::array::from_fn;

use symrs_core::Expr;

use crate::symbolic::{integer, normalize, ratio};

use super::geometry::{add, dot, scale, sub, trace};
use super::{FluidError, Geometry, Vector, map_vector, nonnegative, positive};

/// Velocity, mass density, and the specified pressure model.
#[derive(Clone, Copy, Debug)]
pub struct FluidState<'a> {
    /// Physical velocity components.
    pub velocity: &'a Vector,
    /// Mass density: constant for [`PressureLaw::Incompressible`].
    pub density: &'a Expr,
    /// Mechanical constraint or thermodynamic closure for pressure.
    pub pressure_law: PressureLaw<'a>,
}

/// Choice of pressure model; no implicit energy equation is supplied.
#[derive(Clone, Copy, Debug)]
pub enum PressureLaw<'a> {
    /// Pressure enforces `∇·u = 0` at constant mass density.
    Incompressible(&'a Expr),
    /// Caller supplies the constitutive law already evaluated at the density,
    /// `p = P(ρ)`. This model does not impose a separate energy equation.
    Barotropic(&'a Expr),
    /// Ideal gas with constant adiabatic index `γ > 1` and no heat conduction.
    IdealGas {
        /// Absolute thermal pressure.
        pressure: &'a Expr,
        /// Ratio of specific heats.
        gamma: &'a Expr,
    },
}

/// Shear and bulk stress model.
#[derive(Clone, Copy, Debug)]
pub enum Stress<'a> {
    /// Euler equations (zero viscous stress).
    Inviscid,
    /// Newtonian stress with `τ = μ(∇u + ∇uᵀ − 2/3 div(u) I) + ζ div(u) I`.
    /// Coefficients may vary; spatial derivatives act on the entire tensor.
    Newtonian {
        /// Dynamic shear viscosity `μ`, not kinematic viscosity.
        shear_viscosity: &'a Expr,
        /// Dynamic bulk viscosity `ζ` (zero under Stokes' hypothesis).
        bulk_viscosity: &'a Expr,
    },
}

/// Left-hand sides of the hydrodynamic equations.
#[derive(Clone, Debug)]
pub struct FluidResiduals {
    /// `∇·u` (incompressible) or `∂tρ + ∇·(ρu)` (compressible).
    pub continuity: Expr,
    /// Nonconservative momentum in units of force per volume.
    pub momentum: Vector,
    /// `Dp/Dt + γp∇·u − (γ−1)Q` for ideal gas, with local heating `Q`.
    pub pressure: Option<Expr>,
}

/// Euler or Newtonian Navier–Stokes residuals, with no external force or heat flux.
///
/// # Errors
/// Rejects known nonphysical material values, nonconstant density in an
/// incompressible model, nonconstant `γ`, or unsupported symbolic operations.
pub fn fluid_residuals(
    geometry: &Geometry,
    state: FluidState<'_>,
    stress: Stress<'_>,
) -> Result<FluidResiduals, FluidError> {
    assemble_residuals(geometry, state, stress, None, normalize)
}

impl FluidResiduals {
    /// True if every equation is zero after the supported exact normalizations.
    ///
    /// This is a sufficient check on the domain of the expressions, not a
    /// decision procedure for arbitrary identities or physical assumptions.
    pub fn is_zero(&self) -> bool {
        self.continuity.is_zero()
            && self.momentum.iter().all(Expr::is_zero)
            && self.pressure.as_ref().is_none_or(Expr::is_zero)
    }
}

pub(super) fn assemble_residuals(
    geometry: &Geometry,
    state: FluidState<'_>,
    stress: Stress<'_>,
    force_and_heat: Option<(&Vector, &Expr)>,
    resolve: impl Fn(&Expr) -> Result<Expr, crate::NormalizationError>,
) -> Result<FluidResiduals, FluidError> {
    let pressure = state.pressure(geometry)?;
    let u = state.velocity;
    let velocity_gradient = geometry.vector_gradient(u)?;
    let dilation = trace(&velocity_gradient);
    let continuity = match state.pressure_law {
        PressureLaw::Incompressible(_) => dilation.clone(),
        _ => {
            geometry.time_derivative(state.density)?
                + dot(u, &geometry.gradient(state.density)?)
                + state.density * &dilation
        }
    };
    let advection = from_fn(|i| dot(u, &velocity_gradient[i]));
    let acceleration = add(&geometry.dt(u)?, &advection);
    let mut momentum = add(
        &scale(state.density, &acceleration),
        &geometry.gradient(pressure)?,
    );
    let mut heating = integer(0);
    if let Stress::Newtonian {
        shear_viscosity,
        bulk_viscosity,
    } = stress
    {
        let tensor = newtonian_stress(
            &velocity_gradient,
            &dilation,
            shear_viscosity,
            bulk_viscosity,
        )?;
        momentum = sub(&momentum, &geometry.symmetric_divergence(&tensor)?);
        if matches!(state.pressure_law, PressureLaw::IdealGas { .. }) {
            heating = Expr::add((0..3).map(|i| dot(&tensor[i], &velocity_gradient[i])));
        }
    }
    if let Some((force, heat)) = force_and_heat {
        momentum = sub(&momentum, force);
        heating += heat;
    }
    let pressure = if let PressureLaw::IdealGas { pressure, gamma } = state.pressure_law {
        Some(resolve(
            &(geometry.time_derivative(pressure)?
                + dot(u, &geometry.gradient(pressure)?)
                + gamma * pressure * dilation
                - (gamma - 1) * heating),
        )?)
    } else {
        None
    };
    Ok(FluidResiduals {
        continuity: resolve(&continuity)?,
        momentum: map_vector(&momentum, resolve)?,
        pressure,
    })
}

impl<'a> FluidState<'a> {
    pub(super) fn pressure(self, geometry: &Geometry) -> Result<&'a Expr, FluidError> {
        positive(self.density, "mass density")?;
        match self.pressure_law {
            PressureLaw::Incompressible(pressure) => {
                geometry.constant(self.density, "incompressible mass density")?;
                Ok(pressure)
            }
            PressureLaw::Barotropic(pressure) => Ok(pressure),
            PressureLaw::IdealGas { pressure, gamma } => {
                geometry.constant(gamma, "adiabatic index")?;
                positive(&(gamma - 1), "adiabatic index minus one")?;
                positive(pressure, "absolute pressure")?;
                Ok(pressure)
            }
        }
    }
}

fn newtonian_stress(
    gradient: &[Vector; 3],
    dilation: &Expr,
    shear: &Expr,
    bulk: &Expr,
) -> Result<[Vector; 3], FluidError> {
    nonnegative(shear, "dynamic shear viscosity")?;
    nonnegative(bulk, "bulk viscosity")?;
    let isotropic = (bulk - ratio(2, 3) * shear) * dilation;
    Ok(from_fn(|i| {
        from_fn(|j| {
            let symmetric = shear * (&gradient[i][j] + &gradient[j][i]);
            if i == j {
                symmetric + &isotropic
            } else {
                symmetric
            }
        })
    }))
}
