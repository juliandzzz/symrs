//! Exact symbolic tools for quantum optics, atomic and molecular physics, and classical optics.
//!
//! - [`qoptics`] provides Weyl calculus, single-mode distributions, Gaussian
//!   symplectic algebra, and open-cavity dynamics in phase space.
//! - [`amo`] covers atomic matrix elements, molecular symmetry and Gaussian
//!   molecular integrals, electronic structure, vibrations, and molecular graphs.
//! - [`optics`] covers multipoles, scattering, anisotropic media,
//!   polarization, aberrations and paraxial propagation.

pub mod amo;
pub mod optics;
pub mod qoptics;
