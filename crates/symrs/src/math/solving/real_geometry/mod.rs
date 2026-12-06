//! Exact computations in real algebraic geometry over rational polynomials.

pub mod cad;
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

pub use limits::{CadLimits, GeometryError, GeometryResource};
pub use qe::choose_variable_order;

#[cfg(test)]
mod tests;
