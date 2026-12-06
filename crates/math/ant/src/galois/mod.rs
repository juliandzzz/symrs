//! Certified Galois computations over Q and finite prime-field extensions.

mod finite;
pub mod radicals;
mod rational;
pub mod splitting;

pub use finite::FiniteFieldExtension;
pub use rational::{
    GaloisGroup, GaloisLimits, discriminant_quadratic_subfield, galois_group,
    galois_group_with_limits, root_field_automorphisms,
};
