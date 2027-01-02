//! Exact integer linear programming (branch-and-bound, Gomory cuts, total unimodularity) and exact network flow.

pub mod external;
pub mod flow;
mod mixed_integer;
pub mod total_unimodularity;

pub use mixed_integer::{
    MilpError, MilpLimits, MilpOptimality, MilpOutcome, MilpProof, MilpProofStep,
    MixedIntegerLinearProgram,
};
