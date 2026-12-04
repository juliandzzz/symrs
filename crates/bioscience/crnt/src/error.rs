use symrs::real_geometry::GeometryError;
use symrs::{DifferentiationError, PolynomialError, Symbol, SymbolicMatrixError};
use symrs_algebra::ideal::commutative::CommutativeAlgebraError;
use symrs_algebra::ideal::ideals::ModuleIdealError;
use symrs_core::ExprError;
use thiserror::Error;

/// Deterministic limits on mass-action network construction.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum NetworkResource {
    #[error("species count")]
    Species,
    #[error("complex count")]
    Complexes,
    #[error("reaction count")]
    Reactions,
    #[error("complex molecularity")]
    Molecularity,
    #[error("rate constant bit length")]
    RateBits,
}

/// Invalid network input or an unsuccessful bounded exact analysis.
#[derive(Clone, Debug, Error)]
#[non_exhaustive]
pub enum CrntError {
    #[error("invalid species identifier {0:?}")]
    InvalidSpecies(String),
    #[error("invalid complex syntax {0:?}")]
    InvalidComplex(String),
    #[error("expected one directed reaction with `->`, got {0:?}")]
    InvalidReaction(String),
    #[error("stoichiometric coefficient overflow")]
    StoichiometryOverflow,
    #[error("a rate constant must be a positive rational or an unguarded parameter symbol")]
    InvalidRateConstant,
    #[error("concentration symbol {0:?} cannot also be a parameter")]
    SpeciesParameterConflict(Symbol),
    #[error("network exceeds the {resource} limit ({limit})")]
    NetworkLimit {
        resource: NetworkResource,
        limit: u64,
    },
    #[error("siphon enumeration exceeds the candidate limit ({limit})")]
    SiphonSearchLimit { limit: usize },
    #[error("a boundary face must have at least one zero species")]
    EmptyBoundaryFace,
    #[error("boundary species {0:?} does not occur in the network")]
    UnknownBoundarySpecies(Symbol),
    #[error("expected {expected} conservation totals, got {actual}")]
    TotalCount { expected: usize, actual: usize },
    #[error("a conservation total must be an unguarded rational or parameter symbol")]
    InvalidTotal,
    #[error("missing positive value for {0:?}")]
    MissingValue(Symbol),
    #[error("a positive rational value is required for {0:?}")]
    NonPositiveValue(Symbol),
    #[error("the rational value for {symbol:?} exceeds the {limit}-bit point-value limit")]
    PointValueLimit { symbol: Symbol, limit: u64 },
    #[error("spanning-tree binomials for positive equilibria require weak reversibility")]
    NotWeaklyReversible,
    #[error("univariate steady-state counting requires exactly one species")]
    NotOneSpecies,
    #[error("a zero steady-state polynomial has infinitely many positive roots")]
    InfiniteSteadyStates,
    #[error("the Hurwitz polynomial must have degree at least two for a Hopf pair")]
    NoHopfPair,
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Geometry(#[from] GeometryError),
    #[error(transparent)]
    Ideal(#[from] ModuleIdealError),
    #[error(transparent)]
    CommutativeAlgebra(#[from] CommutativeAlgebraError),
}
