#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

pub mod causal;
pub mod equivariance;
pub mod generative;
pub mod info_geom;
pub mod matrix_calc;
pub mod optim;
pub mod rl;
pub mod rmt;
pub mod scaling;

/// Exact rational coefficients used for probabilities, certificates, and matrix entries.
pub use num_rational::BigRational;
/// The shared scalar DAG and bounded exact concrete matrices from SymRS.
pub use symrs::{Expr, SymbolicExprMatrix};
