//! Exact finite games, quasilinear mechanisms, and single-population dynamics.
//!
//! Inputs are rational and logarithms and exponentials remain exact symbolic
//! expressions. Raw ratios must have positive denominators; no numerical
//! tolerances or floating-point solvers are used.

mod bimatrix;
mod domain;
mod mechanism;
mod replicator;

pub use bimatrix::{BimatrixGame, NashEquilibrium};
pub use domain::GameError;
pub use mechanism::{VcgOutcome, VcgProfile, myerson_virtual_value};
pub use replicator::{EntropicMirrorDescentStep, RelativeEntropyLyapunov, ReplicatorGame};

#[cfg(test)]
mod tests;
