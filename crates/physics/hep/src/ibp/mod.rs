//! Laporta-style integration-by-parts reduction for loop integrals.
//!
//! The module models a family of dimensionally regularized loop integrals
//! with quadratic propagators, generates the exact IBP identities that follow
//! from translation invariance, and reduces target integrals to master
//! integrals.  Two reduction backends are provided: exact sparse elimination
//! over rational functions, and finite-field elimination over `Zp64`
//! followed by rational reconstruction in the remaining scales.

use thiserror::Error;

pub(crate) mod batch;
mod cache;
mod encoding;
mod family;
mod generator;
mod interop;
mod laporta;
mod linear;
mod modular;
mod reconstruct;
mod seeds;
mod syzygy;

pub use cache::{
    CacheReductionOptions, CacheStats, CachedReduction, IbpCacheError, IbpReductionCache,
};
pub use family::{
    Denominator, IntegralFamily, IntegralFamilyBuilder, IntegralFamilyError, IntegralId,
    KiraExport, Propagator, ScalarProduct, SectorAlias, SymmetryMap,
};
pub use generator::{
    IbpGenerator, IbpRelation, SymbolicIbpRule, SymbolicIbpTemplate, SymbolicIndexPattern,
};
pub use interop::{ExternalIbpTables, parse_fire_tables, parse_kira_tables};
pub use laporta::{CertificationKind, IbpSystem, ReductionMethod, ReductionResult, ReductionStats};
pub use linear::{EliminationError, EliminationLimits};
pub use reconstruct::ReconstructionOptions;
pub use seeds::{SectorSeed, SectorSeedPlan, SeedBounds, SeedOptions};
pub use syzygy::{IbpPolynomial, IbpSyzygy, SyzygyError, SyzygyIbpGenerator, SyzygyIbpLimits};

/// Invalid or unsupported data at the external IBP solver boundary.
#[derive(Debug, Error)]
pub enum IbpInteropError {
    /// An external table is not in the supported wire format.
    #[error("invalid {format} table at byte {offset}: {reason}")]
    Table {
        format: &'static str,
        offset: usize,
        reason: String,
    },
    /// The family or its name cannot be represented in Kira’s input format.
    #[error("cannot represent family in Kira: {0}")]
    KiraExport(String),
    /// An external coefficient cannot be interpreted as a rational function.
    #[error("invalid coefficient in rule for {target}, term {term}: {source}")]
    Coefficient {
        target: IntegralId,
        term: IntegralId,
        #[source]
        source: symrs_algebra::RationalFunctionError,
    },
    /// The external rule assigns a nonzero expansion to a known zero sector.
    #[error("external rule for known zero-sector integral {0} has a nonzero expansion")]
    NonzeroZeroSector(IntegralId),
    /// The supplied rules cannot be inserted into the cache.
    #[error(transparent)]
    Cache(#[from] IbpCacheError),
    /// The supplied rules could not be proved from the IBP system.
    #[error(transparent)]
    Verification(#[from] ReductionError),
}

/// Errors from IBP system generation and reduction.
#[derive(Debug, Error)]
pub enum ReductionError {
    /// An allocation failed or its capacity exceeded the address space.
    #[error("IBP allocation exceeds available capacity")]
    Allocation,
    /// The caller interrupted computation or its deadline elapsed.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// Per-sector elimination workspace exhausted.
    #[error(transparent)]
    Elimination(#[from] EliminationError),
    /// Exact loop-routing symmetry discovery failed.
    #[error(transparent)]
    Family(IntegralFamilyError),
    /// Sparse exact elimination failed.
    #[error(transparent)]
    Sparse(#[from] symrs_algebra::SparseMatrixError),
    /// Rational-function normalization failed.
    #[error(transparent)]
    Rational(symrs_algebra::RationalFunctionError),
    /// A target does not belong to the generated system.
    #[error("target {0} is not part of the generated IBP system")]
    MissingTarget(IntegralId),
    /// Modular sampling or reconstruction exhausted its bounds.
    #[error("modular rational reconstruction failed")]
    Reconstruction,
    /// The worker pool for a modular reduction could not be built.
    #[error("could not build the modular reduction worker pool: {0}")]
    WorkerPool(String),
    /// Certification of a reduced representation failed.
    #[error("certification failed for target {0}")]
    Certification(IntegralId),
    /// The seed enumeration exceeds the caller's budget.
    #[error(
        "seed bounds require at least {0} seeds; reduce the bounds or increase the seed budget"
    )]
    SeedLimit(usize),
    /// A sector is empty, contains a non-propagator, or exceeds its positive-power bound.
    #[error("invalid IBP seed sector {0:#x}")]
    InvalidSeedSector(u64),
    /// Projected ranks require a nonempty target list on one cut.
    #[error("top-sector rank requires targets from a single nonempty sector of propagators")]
    InvalidCut,
    /// A recurrence pattern or seed offset has the wrong number of lines.
    #[error("symbolic IBP index pattern and offsets must match the family arity")]
    IndexPattern,
    /// An index shift cannot be represented in the concrete index type.
    #[error("IBP index shift exceeds the i32 power range")]
    IndexOverflow,
}

impl From<symrs_algebra::RationalFunctionError> for ReductionError {
    fn from(error: symrs_algebra::RationalFunctionError) -> Self {
        match error {
            symrs_algebra::RationalFunctionError::Polynomial(
                symrs_algebra::PolynomialError::Cancelled(reason),
            ) => Self::Cancelled(reason),
            other => Self::Rational(other),
        }
    }
}

impl From<IntegralFamilyError> for ReductionError {
    fn from(error: IntegralFamilyError) -> Self {
        match error {
            IntegralFamilyError::Cancelled(reason) => Self::Cancelled(reason),
            other => Self::Family(other),
        }
    }
}
