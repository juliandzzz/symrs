use symrs_algebra::linear::numeric::NumericDecompositionError;
use thiserror::Error;

/// Invalid input or a numerically unresolved lattice invariant.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum DiscreteTopologyError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("invalid Bloch Hamiltonian dimension {0}")]
    InvalidDimension(usize),
    #[error("Hamiltonian entry ({row}, {column}) is not finite")]
    NonFiniteEntry { row: usize, column: usize },
    #[error(
        "Hamiltonian entries ({row}, {column}) and ({column}, {row}) are not Hermitian conjugates"
    )]
    NotHermitian { row: usize, column: usize },
    #[error("Hermitian eigensolver did not converge")]
    EigenNoConvergence,
    #[error("an eigenvalue exceeds the floating-point energy range")]
    EnergyOutOfRange,
    #[error("invalid torus mesh dimensions {0:?}")]
    InvalidMesh([usize; 2]),
    #[error("at mesh point {point:?}: {source}")]
    AtMomentum {
        point: [usize; 2],
        #[source]
        source: Box<Self>,
    },
    #[error("Hamiltonian dimension changed from {expected} to {actual}")]
    DimensionChanged { expected: usize, actual: usize },
    #[error("occupied rank {rank} must be in 1..{dimension}")]
    InvalidRank { rank: usize, dimension: usize },
    #[error("occupied and unoccupied bands have no numerically resolved direct gap")]
    GapClosed,
    #[error("occupied overlap on link {from:?} -> {to:?} is singular or numerically unresolved")]
    UnresolvedOverlap { from: [usize; 2], to: [usize; 2] },
    #[error("plaquette at {0:?} is too close to the principal-phase branch cut")]
    PlaquetteBranchCut([usize; 2]),
    #[error("Wilson spectrum at transverse mesh index {0} could not be resolved")]
    WilsonSpectrum(usize),
    #[error("spin verification requires an even-dimensional Hamiltonian")]
    UnequalSpinBlocks,
    #[error("Hamiltonian violates spin conservation in the specified block basis")]
    SpinMixing,
    #[error("opposite spin blocks violate time reversal in the specified block basis")]
    TimeReversalViolation,
    #[error("spin sectors produced inconsistent Chern numbers {up} and {down}")]
    InconsistentSpinChern { up: i64, down: i64 },
}

impl DiscreteTopologyError {
    pub(super) fn numerical(self, cause: NumericDecompositionError) -> Self {
        match cause {
            NumericDecompositionError::Cancelled(cancelled) => Self::Cancelled(cancelled),
            _ => self,
        }
    }

    pub(super) fn at(self, point: [usize; 2]) -> Self {
        Self::AtMomentum {
            point,
            source: Box::new(self),
        }
    }
}
