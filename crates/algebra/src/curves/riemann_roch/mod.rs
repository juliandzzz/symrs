//! Exact Riemann–Roch spaces on plane curve normalizations and hyperelliptic curves.
//!
//! Plane models may have ordinary nodes at rational affine points but must be
//! smooth at infinity. Square-free hyperelliptic models use a separate infinity chart.
//! Finite support is restricted to closed places over rational projection values.
//! Every place on each relevant fiber, and every place at infinity, is included.

mod coordinates;
mod jet;
mod linear_system;
mod model;
mod nodal;
mod nullspace;
mod place;
mod valuation;

pub use model::{RiemannRochCurve, RiemannRochLimits};
pub use place::{Divisor, Place};

#[cfg(test)]
mod tests;
