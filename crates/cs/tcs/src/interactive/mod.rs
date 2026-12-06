//! Exact polynomial identity tests and the sum-check protocol.

mod pit;
mod sumcheck;

pub use pit::{
    PitResult, SchwartzZippelBound, deterministic_pit, randomized_circuit_pit, randomized_pit,
    schwartz_zippel_bound,
};
pub use sumcheck::{MultilinearExtension, SumCheckProver, SumCheckTranscript, SumCheckVerifier};

/// Invalid inputs to an interactive algebra procedure.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum InteractiveError {
    #[error("the sample set is empty")]
    EmptySample,
    #[error("the hitting set exceeds the evaluation budget")]
    EvaluationBudget,
    #[error("inconsistent variable count or evaluation table size")]
    Shape,
    #[error("a coordinate is not a canonical prime-field residue")]
    Noncanonical,
    #[error("a rational coefficient has a noninvertible denominator in the prime field")]
    BadReduction,
}
