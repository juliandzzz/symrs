//! Exact computations in real algebraic geometry over rational polynomials.

pub mod cad;
pub mod calc;
pub mod formula;
pub mod qe;
pub mod sos;
pub mod sturm_habicht;
pub mod wu;

mod algebraic;
mod lifting;
mod limits;
mod polynomials;
mod projection;
pub(super) mod sign_sweep;

pub use limits::{CadLimits, GeometryError, GeometryResource};
pub use polynomials::{cartesian_polynomials, real_polynomial};
pub use qe::{affine, choose_variable_order};
pub use sos::decompose_sos;

#[cfg(test)]
mod tests;
