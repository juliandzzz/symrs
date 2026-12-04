//! Exact finite Hopf algebras and quantized enveloping algebras.

mod clebsch_gordan;
mod coefficients;
mod finite;
mod finite_examples;
mod highest_weight;
mod pbw;
mod r_matrix;
mod serre;

pub use clebsch_gordan::ClebschGordan;
pub use finite::{HopfAlgebra, HopfElement, SweedlerTensor};
pub use highest_weight::HighestWeightModule;
pub use pbw::{PbwElement, PbwMonomial, PbwTensor, QuantumSl2};
pub use r_matrix::{universal_r, verify_yang_baxter};
pub use serre::{SerreRelation, SerreTerm, q_binomial, q_factorial, q_number, q_serre_relations};

#[derive(Debug, thiserror::Error)]
pub enum QuantumGroupError {
    #[error("invalid quantum group data: {0}")]
    Invalid(&'static str),
    #[error(transparent)]
    Extension(#[from] symrs_algebra::ExtensionError),
    #[error(transparent)]
    RationalFunction(#[from] symrs_algebra::RationalFunctionError),
    #[error(transparent)]
    Lie(#[from] super::lie::LieError),
    #[error(transparent)]
    Matrix(#[from] crate::math::SymbolicMatrixError),
}
