//! Chiral vertex algebras in a right-nested Poincaré–Birkhoff–Witt basis.
//!
//! Unspecified generator pairs have regular OPE. Presentations must admit a
//! positive generator filtration strictly lowered by every contraction, as for
//! freely generated nonlinear vertex algebras. A Jacobi check is independent
//! of registration; additional null-vector quotients are not imposed.
//! Scalars are formal parameters on their common domain of definition.

pub mod affine;
pub mod algebras;
pub mod brst;
pub mod contour;
pub mod field;
mod nop;
pub mod ope;
mod scalar;

pub use field::{Field, Generator, Jet, Parity};
pub use ope::{CftError, OpeAlgebra, Poles};

#[cfg(test)]
mod tests;
