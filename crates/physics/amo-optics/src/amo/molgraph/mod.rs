//! Exact molecular graph symmetry, graph invariants, and homogeneous Hückel theory.

mod cyclohexane;
mod graph;
mod huckel;
mod invariants;
mod stereo;
mod symmetry;
#[cfg(test)]
mod tests;

pub use cyclohexane::CyclohexaneFaces;
pub use graph::{Atom, Bond, BondOrder, MolecularGraph};
pub use huckel::{
    HuckelLevel, HuckelLimits, HuckelSpectrum, SpectralSum, characteristic_polynomial,
    huckel_hamiltonian, huckel_spectrum,
};
pub use invariants::{MatchingLimits, MatchingNumbers, matching_numbers, wiener_index};
pub use stereo::{StereoConfiguration, Stereocenter, Stereochemistry, stereochemistry};
pub use symmetry::{MolecularSymmetry, MolecularSymmetryLimits, molecular_symmetry};

use symrs::math::{
    RealAlgebraicError, SymbolicMatrixError, combinatorics::polya::PolyaError,
    group_theory::BsgsError,
};
use symrs_core::BudgetExceeded;
use thiserror::Error;

/// Invalid model inputs or a bounded exact computation that did not finish.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum MolGraphError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("atomic number {0} is outside 1..=118")]
    InvalidAtomicNumber(u8),
    #[error("atom index {index} is outside a graph of order {order}")]
    UnknownAtom { index: usize, order: usize },
    #[error("atom {0} cannot be bonded to itself")]
    SelfBond(usize),
    #[error("multiple bonds specified between atoms {0} and {1}")]
    DuplicateBond(usize, usize),
    #[error("site {0} was listed more than once")]
    DuplicateSite(usize),
    #[error("molecular graph order {order} exceeds limit {limit}")]
    OrderLimit { order: usize, limit: usize },
    #[error("automorphism search exceeds the limit of {0} candidate trials")]
    SymmetrySearchLimit(usize),
    #[error("automorphism group order exceeds the limit of {0}")]
    AutomorphismLimit(usize),
    #[error("matching enumeration exceeds the limit of {0} induced subgraphs")]
    MatchingLimit(usize),
    #[error("the Wiener index requires a connected graph")]
    DisconnectedGraph,
    #[error("stereocenter {site} cannot be certified: {reason}")]
    UncertifiedStereocenter { site: usize, reason: &'static str },
    #[error("configuration has {actual} orientations; expected {expected}")]
    ConfigurationSize { expected: usize, actual: usize },
    #[error("{electrons} π electrons exceed the capacity of {sites} Hückel sites")]
    ElectronCapacity { sites: usize, electrons: usize },
    #[error("an isolated-double-bond reference requires an even electron count, got {0}")]
    OddLocalizedReference(usize),
    #[error("cannot produce a spectral enclosure of nonpositive width")]
    InvalidEnclosureWidth,
    #[error("spectral enclosure exceeds the limit of {0} refinement rounds")]
    EnclosureLimit(usize),
    #[error(transparent)]
    Group(#[from] BsgsError),
    #[error(transparent)]
    Polya(#[from] PolyaError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    AlgebraicRoot(#[from] RealAlgebraicError),
}

impl MolGraphError {
    fn work(error: BudgetExceeded, exhausted: fn(usize) -> Self) -> Self {
        match error {
            BudgetExceeded::Cancelled(reason) => Self::Cancelled(reason),
            BudgetExceeded::Exhausted { limit } => exhausted(limit),
            BudgetExceeded::Overflow => exhausted(usize::MAX),
        }
    }
}

type Result<T> = std::result::Result<T, MolGraphError>;

fn check_order(order: usize, limit: usize) -> Result<()> {
    if order > limit {
        return Err(MolGraphError::OrderLimit { order, limit });
    }
    Ok(())
}
