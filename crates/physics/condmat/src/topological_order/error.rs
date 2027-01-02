//! Error and resource-limit types for intrinsic topological orders and Levin-Wen string-net models.

use std::convert::Infallible;
use symrs_algebra::linear::exact_field::FieldError;
use symrs_algebra::linear::normal_forms::MatrixShapeError;
use symrs_core::Cancelled;
use thiserror::Error;

/// Result alias for topological-order computations.
pub type Result<T> = std::result::Result<T, TopologicalOrderError>;

/// Resource bounds governing exact symbolic and combinatorial topological-order algorithms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TopologicalOrderLimits {
    /// Maximum number of simple objects (rank) in a fusion or braided category.
    pub max_rank: usize,
    /// Maximum dimension of an Abelian Chern-Simons K-matrix.
    pub max_k_matrix_dim: usize,
    /// Maximum finite discriminant-group order enumerated explicitly.
    pub max_group_order: usize,
    /// Maximum discriminant-group order for exhaustive Lagrangian-subgroup search.
    pub max_lagrangian_search_order: usize,
    /// Maximum total polynomial degree allowed during Groebner-basis solves.
    pub max_groebner_degree: usize,
    /// Maximum Groebner basis size during pentagon/hexagon solves.
    pub max_groebner_basis: usize,
    /// Maximum lattice Hilbert-space dimension for exact Levin-Wen operator matrices.
    pub max_hilbert_dim: usize,
    /// Maximum Ocneanu tube-algebra dimension for Drinfeld-center extraction.
    pub max_tube_dim: usize,
}

impl Default for TopologicalOrderLimits {
    fn default() -> Self {
        Self {
            max_rank: 32,
            max_k_matrix_dim: 16,
            max_group_order: 4_096,
            max_lagrangian_search_order: 256,
            max_groebner_degree: 16,
            max_groebner_basis: 256,
            max_hilbert_dim: 4_096,
            max_tube_dim: 1_024,
        }
    }
}

impl TopologicalOrderLimits {
    /// Sets the maximum category rank.
    #[must_use]
    pub const fn with_max_rank(mut self, max_rank: usize) -> Self {
        self.max_rank = max_rank;
        self
    }

    /// Sets the maximum K-matrix dimension.
    #[must_use]
    pub const fn with_max_k_matrix_dim(mut self, max_k_matrix_dim: usize) -> Self {
        self.max_k_matrix_dim = max_k_matrix_dim;
        self
    }

    /// Sets the maximum explicitly enumerated finite abelian group order.
    #[must_use]
    pub const fn with_max_group_order(mut self, max_group_order: usize) -> Self {
        self.max_group_order = max_group_order;
        self
    }

    /// Sets the maximum group order for exhaustive Lagrangian subgroup enumeration.
    #[must_use]
    pub const fn with_max_lagrangian_search_order(
        mut self,
        max_lagrangian_search_order: usize,
    ) -> Self {
        self.max_lagrangian_search_order = max_lagrangian_search_order;
        self
    }

    /// Sets the maximum Groebner-basis polynomial degree.
    #[must_use]
    pub const fn with_max_groebner_degree(mut self, max_groebner_degree: usize) -> Self {
        self.max_groebner_degree = max_groebner_degree;
        self
    }

    /// Sets the maximum Groebner-basis element count.
    #[must_use]
    pub const fn with_max_groebner_basis(mut self, max_groebner_basis: usize) -> Self {
        self.max_groebner_basis = max_groebner_basis;
        self
    }

    /// Sets the maximum string-net Hilbert-space dimension.
    #[must_use]
    pub const fn with_max_hilbert_dim(mut self, max_hilbert_dim: usize) -> Self {
        self.max_hilbert_dim = max_hilbert_dim;
        self
    }

    /// Sets the maximum Ocneanu tube-algebra dimension.
    #[must_use]
    pub const fn with_max_tube_dim(mut self, max_tube_dim: usize) -> Self {
        self.max_tube_dim = max_tube_dim;
        self
    }
}

/// Structured error for intrinsic topological-order, Chern-Simons K-matrix, and string-net calculations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum TopologicalOrderError {
    /// The caller interrupted the computation or its deadline elapsed.
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    /// An exact matrix could not be represented with the requested shape.
    #[error(transparent)]
    MatrixShape(#[from] MatrixShapeError),
    /// Exact expression arithmetic could not form an elimination coefficient.
    #[error(transparent)]
    Expression(#[from] symrs_core::ExprError),
    /// An exact scalar or its domain guards could not be certified.
    #[error("cannot decide whether a symbolic elimination pivot is zero")]
    InconclusivePivot,
    /// A required exact quotient could not be formed.
    #[error("noninvertible pivot in exact elimination")]
    NonUnit,
    /// A fusion ring or category was supplied with zero simple objects.
    #[error("topological order requires at least one simple object (the vacuum)")]
    EmptyObjects,
    /// An object index lies outside `0..rank`.
    #[error("object index {index} out of range for rank {rank}")]
    InvalidObjectIndex { index: usize, rank: usize },
    /// A simple-object label was not found.
    #[error("unknown simple object label `{0}`")]
    UnknownObjectLabel(String),
    /// Duplicate simple-object label encountered.
    #[error("duplicate simple object label `{0}`")]
    DuplicateObjectLabel(String),
    /// Vacuum axiom violated.
    #[error("invalid vacuum object: {detail}")]
    InvalidVacuum { detail: String },
    /// Dual / rigidity axiom violated.
    #[error("invalid dual structure: {detail}")]
    InvalidDual { detail: String },
    /// Fusion-ring axiom violated (e.g. non-associativity or inconsistent tensor shape).
    #[error("invalid fusion ring: {detail}")]
    FusionViolation { detail: String },
    /// Operation requires multiplicity-free fusion channels ($N_{ab}^c \le 1$).
    #[error("multiplicity-free fusion required, but N({a}, {b} -> {c}) = {multiplicity}")]
    MultiplicityUnsupported {
        a: usize,
        b: usize,
        c: usize,
        multiplicity: usize,
    },
    /// Invalid F-symbol data or pentagon/triangle/unitarity failure.
    #[error("invalid F-symbols: {detail}")]
    InvalidFSymbol { detail: String },
    /// Invalid R-symbol data or hexagon/modularity failure.
    #[error("invalid R-symbols: {detail}")]
    InvalidRSymbol { detail: String },
    /// Invalid Abelian K-matrix or charge vector.
    #[error("invalid K-matrix: {detail}")]
    InvalidKMatrix { detail: String },
    /// Invalid trivalent graph or string-net configuration.
    #[error("invalid string-net graph or state: {detail}")]
    InvalidGraph { detail: String },
    /// Invalid model constructor parameter.
    #[error("invalid parameter: {detail}")]
    InvalidParameter { detail: String },
    /// Exact algebraic backend (Smith form, Groebner basis, or matrix inversion) failed.
    #[error("exact algebra failure: {detail}")]
    AlgebraFailure { detail: String },
    /// Polynomial system for F-symbols or R-symbols has no solution or could not be isolated.
    #[error("equation system unsolvable: {detail}")]
    SolverUnsolvable { detail: String },
    /// A configured resource limit was exceeded.
    #[error("resource limit `{resource}` exceeded (limit {limit})")]
    LimitExceeded {
        resource: &'static str,
        limit: usize,
    },
}

impl<E> From<FieldError<E>> for TopologicalOrderError
where
    Self: From<E>,
{
    fn from(error: FieldError<E>) -> Self {
        match error {
            FieldError::Cancelled(e) => Self::Cancelled(e),
            FieldError::Shape(e) => Self::MatrixShape(e),
            FieldError::Arithmetic(e) => Self::from(e),
            FieldError::NonUnit => Self::NonUnit,
        }
    }
}

impl From<Infallible> for TopologicalOrderError {
    fn from(never: Infallible) -> Self {
        match never {}
    }
}
