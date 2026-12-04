//! Differential-algebraic equation (DAE) structural Pantelides index reduction and BLT tearing.

pub(crate) mod affine;
mod blt;
mod pantelides;

pub use blt::{
    BltBlock, BltDecomposition, IncidenceGraph, IncidenceVertex, Matching, StructuralError,
    StructuralLimits,
};
pub use pantelides::{DaeSystem, PantelidesError, PantelidesLimits, ReducedDae, pantelides_reduce};

#[cfg(test)]
mod tests;
