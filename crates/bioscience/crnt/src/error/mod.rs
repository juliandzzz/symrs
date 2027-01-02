use symrs::math::{
    DifferentiationError, LinearProgramError, RationalFunctionError, RealAlgebraicError,
    SymbolicMatrixError,
};
use symrs::real_geometry::GeometryError;
use symrs::{PolynomialError, Symbol};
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
    #[error("a positive value is required for {0:?}")]
    NonPositiveValue(Symbol),
    #[error("the rational value for {symbol:?} exceeds the {limit}-bit point-value limit")]
    PointValueLimit { symbol: Symbol, limit: u64 },
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(
        "the exact point value for {0:?} must be a rational or a rational multiple of one square root"
    )]
    UnsupportedPointValue(Symbol),
    #[error("spanning-tree binomials for positive equilibria require weak reversibility")]
    NotWeaklyReversible,
    #[error("univariate steady-state counting requires exactly one species")]
    NotOneSpecies,
    #[error("a zero steady-state polynomial has infinitely many positive roots")]
    InfiniteSteadyStates,
    #[error("the Hurwitz polynomial must have degree at least two for a Hopf pair")]
    NoHopfPair,
    #[error("invalid positive steady-state witness: {reason}")]
    InvalidSteadyStateWitness { reason: &'static str },
    #[error("ACR {resource} exceeds the limit ({limit})")]
    AcrLimitExceeded {
        resource: &'static str,
        limit: usize,
    },
    #[error("ACR species {0:?} does not occur in the network")]
    UnknownAcrSpecies(Symbol),
    #[error("invalid QSSA model: {reason}")]
    InvalidReduction { reason: &'static str },
    #[error("unsupported QSSA model: {reason}")]
    UnsupportedReduction { reason: &'static str },
    #[error("fast quasi-steady-state equations are identically singular")]
    SingularFastSubsystem,
    #[error("invalid QSSA point: {reason}")]
    InvalidReductionPoint { reason: &'static str },
    #[error("invalid molecular formula {input:?} at byte {offset}: {reason}")]
    InvalidMolecularFormula {
        input: String,
        offset: usize,
        reason: &'static str,
    },
    #[error("invalid stoichiometry balance input: {reason}")]
    InvalidStoichiometryBalance { reason: &'static str },
    #[error("stoichiometry balance {resource} exceeds the limit ({limit})")]
    StoichiometryBalanceLimit {
        resource: &'static str,
        limit: usize,
    },
    #[error("invalid bifurcation input: {reason}")]
    InvalidBifurcation { reason: &'static str },
    #[error(transparent)]
    SparseAd(#[from] symrs_sparse_ad::ad::SparseAdError),
    #[error(transparent)]
    Batch(#[from] symrs_sparse_ad::ad::SparseBatchError),
    #[error(transparent)]
    Kernel(std::sync::Arc<symrs_sparse_ad::kernel::KernelError>),
    #[error(transparent)]
    Sos(std::sync::Arc<symrs_verify::sos::SosError>),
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
    NewtonPolytope(#[from] symrs::solvers::homotopy::HomotopyError),
    #[error(transparent)]
    Ideal(#[from] ModuleIdealError),
    #[error(transparent)]
    CommutativeAlgebra(#[from] CommutativeAlgebraError),
    #[error(transparent)]
    LinearProgram(#[from] LinearProgramError),
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error(transparent)]
    RealAlgebraic(#[from] RealAlgebraicError),
}
