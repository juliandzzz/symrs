//! Symbolic Euler, Newtonian fluid and magnetohydrodynamic equations.
//!
//! Fields are smooth, real [`Expr`]s on the supplied chart; all other free
//! symbols are parameters. Cylindrical operations use `R > 0`. Physical sign
//! checks reject violations identifiable by exact normalization to a rational
//! value; undecided signs and constitutive hypotheses are caller obligations.
//! Residuals are left-hand sides of equations set equal to zero.

use num_traits::Signed;
use symrs::DifferentiationError;
use symrs_core::{Expr, ExprError};
use thiserror::Error;

use crate::symbolic::{is_zero, normalize};

mod conservation;
mod equilibria;
mod exact;
mod geometry;
mod hydrodynamics;
mod mhd;

pub use conservation::{
    LocalBalance, cross_helicity, cross_helicity_balance, kinetic_helicity,
    kinetic_helicity_balance, magnetic_helicity, magnetic_helicity_balance, vorticity_residual,
};
pub use equilibria::{SolovevEquilibrium, SolovevParameters, grad_shafranov_residual, solovev};
pub use exact::{
    AlfvenParameters, ExactFlow, ExactMhd, alfven_wave, beltrami, plane_couette, plane_poiseuille,
    taylor_green,
};
pub use geometry::{Geometry, Vector};
pub use hydrodynamics::{FluidResiduals, FluidState, PressureLaw, Stress, fluid_residuals};
pub use mhd::{MagneticTransport, MhdResiduals, ideal_gas_mhd_energy_balance, mhd_residuals};

/// Invalid input or an expression operation unsupported by the symbolic backend.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum FluidError {
    /// A coordinate was not an unrestricted atomic symbol.
    #[error("coordinate {0} must be an unrestricted symbol")]
    InvalidCoordinate(&'static str),
    /// One differentiation symbol occupied two coordinate slots.
    #[error("coordinate symbols must be distinct; duplicate {0}")]
    RepeatedCoordinate(String),
    /// A formula is defined on a different chart.
    #[error("this operation requires {0}")]
    WrongGeometry(&'static str),
    /// A parameter known exactly violates a physical sign or nonzero requirement.
    #[error("{parameter} must be {requirement}")]
    InvalidParameter {
        /// Quantity which violated its domain.
        parameter: &'static str,
        /// Domain requirement.
        requirement: &'static str,
    },
    /// A quantity required to be constant depends on a coordinate.
    #[error("{0} must be constant in space and time")]
    NonConstantParameter(&'static str),
    /// A time-dependent quantity was supplied to a static equilibrium equation.
    #[error("{0} must be independent of time")]
    NonStationaryField(&'static str),
    /// The requested conservation law is defined for the ideal-gas closure.
    #[error("this energy balance requires the ideal-gas pressure closure")]
    RequiredIdealGasClosure,
    /// Arithmetic could not construct a defined real expression.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// A required derivative could not be constructed.
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
}

fn positive(value: &Expr, parameter: &'static str) -> Result<(), FluidError> {
    require_sign(value, parameter, "positive", Signed::is_positive)
}

fn nonnegative(value: &Expr, parameter: &'static str) -> Result<(), FluidError> {
    require_sign(value, parameter, "nonnegative", |x| !x.is_negative())
}

fn nonzero(value: &Expr, parameter: &'static str) -> Result<(), FluidError> {
    if is_zero(value) {
        return Err(FluidError::InvalidParameter {
            parameter,
            requirement: "nonzero",
        });
    }
    Ok(())
}

fn require_sign(
    value: &Expr,
    parameter: &'static str,
    requirement: &'static str,
    accept: impl FnOnce(&num_rational::BigRational) -> bool,
) -> Result<(), FluidError> {
    if let Some(value) = normalize(value).as_rational()
        && !accept(value)
    {
        return Err(FluidError::InvalidParameter {
            parameter,
            requirement,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
