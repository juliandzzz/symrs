//! Symbolic differential geometry, general relativity, and exterior forms.

#![allow(clippy::mutable_key_type)]

pub mod adm;
pub mod curvature;
pub mod forms;
pub mod metric;
pub mod petrov;
pub mod symmetry;
pub mod tensor;
pub mod variation;

mod chart;
mod scalar;

use thiserror::Error;

pub use adm::{AdmDecomposition, AdmError};
pub use curvature::{Connection, Curvature};
pub use forms::{DifferentialForm, FormError, FrameSign, Orientation, OrthonormalFrame};
pub use forms::{gauge, symplectic};
pub use metric::{Chart, MetricTensor, Signature};
pub use petrov::{ComplexExpr, NullTetrad, PetrovError, PetrovType, WeylScalars};
pub use scalar::DiffgeomLimits;
pub use symmetry::{
    KillingConservedQuantityError, geodesic_equations, is_conformal_killing_vector,
    is_killing_vector, killing_conserved_quantity, killing_equations,
};
pub use tensor::CoordinateTensor;
pub use variation::{
    BransDickeEquations, brans_dicke, covariant_divergence, einstein_hilbert, f_r,
};

/// Invalid inputs, undecidable symbolic checks, and exhausted exact-work bounds.
#[derive(Debug, Error)]
pub enum GeometryError {
    #[error("a coordinate chart cannot be empty")]
    EmptyChart,
    #[error("duplicate coordinate {0:?}")]
    DuplicateCoordinate(symrs::Symbol),
    #[error("component axis {index} is outside chart dimension {dimension}")]
    Index { index: usize, dimension: usize },
    #[error("expected {expected} components, got {actual}")]
    Shape { expected: usize, actual: usize },
    #[error("expected {expected} indices, got {actual}")]
    Rank { expected: usize, actual: usize },
    #[error("slot {slot} is outside tensor rank {rank}")]
    TensorSlot { slot: usize, rank: usize },
    #[error("slot {0} cannot be contracted twice")]
    RepeatedSlot(usize),
    #[error("tensor slot variance does not match the requested contraction or index change")]
    SlotVariance,
    #[error(
        "expected tensor variance ({expected_upper}, {expected_lower}), got ({actual_upper}, {actual_lower})"
    )]
    Variance {
        expected_upper: usize,
        expected_lower: usize,
        actual_upper: usize,
        actual_lower: usize,
    },
    #[error("tensors must use the same coordinate chart")]
    ChartMismatch,
    #[error("metric entries ({row}, {column}) and ({column}, {row}) do not agree")]
    AsymmetricMetric { row: usize, column: usize },
    #[error("the metric is identically singular or singular at the requested point")]
    SingularMetric,
    #[error("the requested point violates a metric domain restriction")]
    OutsideMetricDomain,
    #[error("the inertia could not be decided; use an exact point or supply a signature domain")]
    UndeterminedSignature,
    #[error("specified metric signature is inconsistent with its dimension or exact inertia")]
    InvalidSignature,
    #[error("Weyl curvature requires at least three coordinates, got {0}")]
    WeylDimension(usize),
    #[error("spatial curvature must be -1, 0, or 1, got {0}")]
    SpatialCurvature(i8),
    #[error("metric parameter {parameter} must be independent of coordinate {coordinate}")]
    CoordinateDependentParameter {
        parameter: &'static str,
        coordinate: String,
    },
    #[error("{resource} exceeded its exact-work limit of {limit}")]
    Limit {
        resource: &'static str,
        limit: usize,
    },
    #[error("geometry dimensions overflow addressable storage")]
    SizeOverflow,
    #[error(transparent)]
    Cancelled(#[from] symrs::Cancelled),
    #[error(transparent)]
    Allocation(#[from] std::collections::TryReserveError),
    #[error(transparent)]
    Expression(#[from] symrs::ExprError),
    #[error(transparent)]
    Differentiation(#[from] symrs::math::DifferentiationError),
    #[error(transparent)]
    Matrix(#[from] symrs::math::SymbolicMatrixError),
    #[error(transparent)]
    FieldMatrix(#[from] symrs::math::RationalFunctionMatrixError),
    #[error(transparent)]
    Rational(#[from] symrs::math::RationalFunctionError),
}
