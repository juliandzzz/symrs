//! Exact rotation and permutation intertwiners, graph filters, and ReLU robustness.
//!
//! - [`so3`] couples integer-spin spherical irreps and changes triple-coupling order.
//! - [`permutation`] constructs finite symmetric-group orbit bases. Equivariance
//!   means the map kernel is constant on simultaneous index orbits; entries
//!   are in the same orbit exactly when they induce the same set partition.
//! - [`graph`] filters signals with Laplacian polynomials and certifies decay
//!   to the componentwise mean.
//! - [`robustness`] checks rational affine/ReLU networks against linear output bounds.

pub mod graph;
pub mod permutation;
pub mod robustness;
pub mod so3;

#[cfg(test)]
mod tests;
