use symrs_algebra::linear::normal_forms::{MatrixShapeError, NormalFormError};
use thiserror::Error;

/// Invalid topological data or an exact computation that exceeds its supported size.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum TopologyError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    MatrixShape(#[from] MatrixShapeError),
    #[error(transparent)]
    NormalForm(#[from] NormalFormError),
    #[error("invalid simplex with vertices {vertices:?}")]
    InvalidSimplex { vertices: Vec<usize> },
    #[error("simplex {simplex:?} of the subcomplex is absent from the ambient complex")]
    NotSubcomplex { simplex: Vec<usize> },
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
    #[error("the cyclic coefficient modulus must be positive")]
    InvalidCoefficientModulus,
    #[error("cell {cell} has an invalid attaching map")]
    InvalidAttachingMap { cell: usize },
    #[error("the endpoints or attaching words of the 2-skeleton were not supplied")]
    MissingAttachingData,
    #[error("only CW complexes of dimension at most two can be triangulated from edge walks")]
    UnsupportedCwTriangulation,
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
    #[error("invalid link diagram: expected a nonempty link and paired oriented arc labels")]
    InvalidLinkDiagram,
    #[error("the signed link diagram has a nonplanar rotation system")]
    NonPlanarLinkDiagram,
    #[error("invalid Artin generator or strand count for B_{strands}")]
    InvalidBraidWord { strands: usize },
    #[error("exact knot computation exceeds the {resource} limit of {limit}")]
    KnotLimit {
        resource: &'static str,
        limit: usize,
    },
    #[error("Khovanov Euler characteristic differs from the normalized Jones polynomial")]
    KnotEulerMismatch,
    #[error("expected an odd prime characteristic, got {0}")]
    ExpectedOddPrime(u64),
    #[error("invalid graded Steenrod module action")]
    InvalidSteenrodModule,
    #[error("Steenrod module validation exceeds the Adem work limit of {limit}")]
    AdemValidationLimit { limit: usize },
    #[error("Adams bidegree ({s}, {t}) is outside the computed range")]
    AdamsOutOfRange { s: usize, t: i32 },
    #[error("incompatible classes in Adams Ext")]
    IncompatibleAdamsClasses,
}
