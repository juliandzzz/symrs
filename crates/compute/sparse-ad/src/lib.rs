//! Graph-colored sparse Jacobian/Hessian AD, symbolic KKT construction, and C99/Rust/SIMD kernel emission.

pub mod ad;
pub mod assembly;
pub mod coloring;
pub mod dae;
pub mod integrator;
pub mod interop;
pub mod kernel;
pub mod kkt;
pub mod krylov;
pub mod nlp;
pub mod sensitivity;
pub mod stage;

pub use interop::{
    MpsConstraint, MpsError, MpsLinearProgram, MpsRowSense, MpsVariable, export_mps, parse_mps,
};
pub use nlp::{CooMatrix, CsrMatrix, NlpEvaluator, SparseMatrixEvaluator};
