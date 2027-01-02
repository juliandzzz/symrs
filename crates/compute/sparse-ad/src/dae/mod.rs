//! Differential-algebraic equation (DAE) structural Pantelides index reduction and BLT tearing.

pub mod affine;
mod alias;
mod blt;
mod chart;
mod pantelides;
mod tearing;

pub use blt::{
    BltBlock, BltDecomposition, IncidenceGraph, IncidenceVertex, Matching, StructuralError,
    StructuralLimits,
};
pub use chart::IndexOneDae;
pub use pantelides::{DaeSystem, PantelidesError, PantelidesLimits, ReducedDae, pantelides_reduce};
