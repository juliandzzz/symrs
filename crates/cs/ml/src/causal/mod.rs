//! Exact graphical identification, structural causal models, and influence functions.

pub mod eif;
mod graph;
mod id;
mod kernel;
pub mod scm;

pub use graph::{Admg, GraphError};
pub use id::{Hedge, IdentificationError, identify};
pub use kernel::{Estimand, EvaluationError, Kernel, ObservationalLaw};

#[cfg(test)]
mod tests;
