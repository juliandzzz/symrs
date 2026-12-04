//! Reversible nucleotide chains, Fourier-coordinate quartet geometry and tree likelihoods.

mod fourier;
mod pruning;
mod quartet;
mod spectrum;
mod substitution;
pub use fourier::{FourierError, GroupModel};
pub use pruning::LikelihoodTree;
pub use quartet::{InvariantError, QuartetSplit, identifiable_cfn_split};
pub use substitution::{DnaModel, ReversibleDna, SubstitutionError};

/// Entries are in A, C, G, T order; rows index the state before a transition.
pub type DnaMatrix = [[symrs::Expr; 4]; 4];

#[cfg(test)]
mod tests;
