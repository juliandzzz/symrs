//! Laporta-style integration-by-parts reduction for loop integrals.
//!
//! The module models a family of dimensionally regularized loop integrals
//! with quadratic propagators, generates the exact IBP identities that follow
//! from translation invariance, and reduces target integrals to master
//! integrals.  Two reduction backends are provided: exact sparse elimination
//! over rational functions, and finite-field elimination over `Zp64`
//! followed by rational reconstruction in the remaining scales.

use thiserror::Error;

mod cache;
mod encoding;
mod family;
mod generator;
mod interop;
mod laporta;
mod linear;
mod modular;
mod reconstruct;
mod syzygy;

pub use cache::{
    CacheReductionOptions, CacheStats, CachedReduction, IbpCacheError, IbpReductionCache,
};
pub use family::{
    Denominator, IntegralFamily, IntegralFamilyBuilder, IntegralFamilyError, IntegralId,
    KiraExport, Propagator, ScalarProduct, SymmetryMap,
};
pub use generator::{
    IbpGenerator, IbpRelation, SymbolicIbpRule, SymbolicIbpTemplate, SymbolicIndexPattern,
};
pub use interop::{ExternalIbpTables, parse_fire_tables, parse_kira_tables};
pub use laporta::{
    IbpSystem, ReductionMethod, ReductionResult, ReductionStats, SeedBounds, SeedOptions,
};
pub use reconstruct::ReconstructionOptions;
pub use syzygy::{IbpPolynomial, IbpSyzygy, SyzygyError, SyzygyIbpGenerator};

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
    /// Sparse exact elimination failed.
    #[error(transparent)]
    Sparse(#[from] symrs_algebra::SparseMatrixError),
    /// Rational-function normalization failed.
    #[error(transparent)]
    Rational(#[from] symrs_algebra::RationalFunctionError),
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
    #[error("seed bounds generate {0} seeds; reduce the bounds or increase the seed budget")]
    SeedLimit(usize),
    /// A recurrence pattern or seed offset has the wrong number of lines.
    #[error("symbolic IBP index pattern and offsets must match the family arity")]
    IndexPattern,
    /// An index shift cannot be represented in the concrete index type.
    #[error("IBP index shift exceeds the i32 power range")]
    IndexOverflow,
}
