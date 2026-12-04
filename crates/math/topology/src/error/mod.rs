use symrs_algebra::linear::normal_forms::{MatrixShapeError, NormalFormError};
use thiserror::Error;

/// Invalid topological data or an exact computation that exceeds its supported size.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum TopologyError {
    #[error(transparent)]
    MatrixShape(#[from] MatrixShapeError),
    #[error(transparent)]
    NormalForm(#[from] NormalFormError),
    #[error("invalid simplex with vertices {vertices:?}")]
    InvalidSimplex { vertices: Vec<usize> },
    #[error("degree {degree} has no cell numbered {index}")]
    InvalidCell { degree: usize, index: usize },
    #[error("boundary in degree {degree} has shape {actual:?}, expected {expected:?}")]
    BoundaryShape {
        degree: usize,
        expected: (usize, usize),
        actual: (usize, usize),
    },
    #[error("the composite of boundaries from degree {degree} is nonzero")]
    BoundarySquared { degree: usize },
    #[error("incompatible dimensions")]
    IncompatibleDimensions,
    #[error("the coefficient domains are incompatible")]
    IncompatibleCoefficients,
    #[error("invalid scalar in the specified coefficient domain")]
    InvalidCoefficient,
    #[error("cell {cell} has an invalid attaching map")]
    InvalidAttachingMap { cell: usize },
    #[error("the endpoints or attaching words of the 2-skeleton were not supplied")]
    MissingAttachingData,
    #[error("a size or degree overflows the address space")]
    SizeOverflow,
    #[error("{0} is not a prime characteristic")]
    InvalidPrime(u64),
    #[error("invalid filtration value or absent/later face for simplex {simplex:?}")]
    InvalidFiltration { simplex: Vec<usize> },
    #[error("invalid distance matrix shape, entries, or Euclidean realizability")]
    InvalidDistanceMatrix,
    #[error("invalid point coordinates or filtration cutoff")]
    InvalidPointCloud,
    #[error("invalid persistence interval")]
    InvalidPersistenceInterval,
    #[error("the Wasserstein order must be finite and at least one")]
    InvalidWassersteinOrder,
    #[error("the complex is not connected")]
    Disconnected,
    #[error("Morse pairs must be disjoint facet-cofacet incidences")]
    InvalidMorsePair,
    #[error("the directed Hasse graph of the matching contains a cycle")]
    MorseCycle,
    #[error("a group word uses an unknown generator")]
    InvalidGroupWord,
    #[error("generator images do not define a compatible group homomorphism")]
    InvalidGroupHomomorphism,
    #[error("the map fails to commute with the boundary in degree {degree}")]
    InvalidChainMap { degree: usize },
    #[error("the double complex identities fail at bidegree ({p}, {q})")]
    InvalidDoubleComplex { p: usize, q: usize },
    #[error("the data are not homogeneous in the prescribed grading")]
    InvalidGrading,
}
