//! Atomic transitions, molecular symmetry, and exact molecular-structure calculations.
//!
//! - [`manybody`] derives electronic-structure equations from spin-orbital
//!   Wick algebra, traces closed-shell spin, and plans dense contractions.
//! - [`vibrational`] constructs internal coordinates and Wilson matrices,
//!   and computes anharmonic corrections and transition-state rates.
//! - [`molgraph`] computes molecular symmetries, substitution orbits,
//!   stereochemistry, and certified Hückel spectral data.

pub mod angular;
pub mod integrals;
pub mod manybody;
pub mod molgraph;
pub mod point_group;
pub mod vibrational;
