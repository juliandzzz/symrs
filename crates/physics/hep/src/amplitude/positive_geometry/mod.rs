//! Exact positive Grassmannians, canonical forms and twisted intersections.

use symrs_algebra::ParametricPolynomialError;
use symrs_algebra::factorization::multivariate_factorization::{
    MultivariateFactorizationError, MultivariateFactorizationResourceLimit,
};

mod canonical;
mod fibration;
mod grassmannian;
mod twisted;

pub use canonical::polar_volume_canonical_form;
pub use canonical::{ProjectivePolygon, ProjectiveSimplex, triangulated_canonical_form};
pub use fibration::{AffineBetaFibration, CoupledTwist2D, GaussManinFibration};
pub use grassmannian::{
    DecoratedImage, GrassmannianPoint, PluckerRelation, PositroidCell, plucker_relations,
    three_term_plucker_relations,
};
pub use twisted::{LogarithmicTwist, RationalOneForm, product_twisted_intersection};

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum PositiveGeometryError {
    #[error("invalid dimensions, orientation, indices, or projective data")]
    Parameters,
    #[error("the matrix is rank deficient or the simplex is degenerate")]
    Degenerate,
    #[error("the oriented Grassmannian point is not totally nonnegative")]
    NotNonnegative,
    #[error(
        "twisted intersection requires nonresonant residues and split poles supported on the twist"
    )]
    TwistedPoles,
    #[error("coupled twist requires two distinct coordinates and nonzero polynomial factors")]
    CoupledCoordinates,
    #[error("twist exponents must be independent of both integration coordinates")]
    CoordinateExponent,
    #[error("fiber residues at the finite twist poles and infinity must be nonintegral")]
    FiberResonance,
    #[error("the form has a fiber pole outside the twist divisor")]
    UnsupportedFiberPole,
    #[error("a base one-form has no meromorphic local primitive (resonance)")]
    BaseResonance,
    #[error("base Laurent order exceeds the representable range")]
    BaseLaurentOrder,
    #[error("could not certify exact base polynomial factorization")]
    BaseFactorization,
    #[error("base factorization exhausted its budget: {0:?}")]
    BaseFactorizationLimit(MultivariateFactorizationResourceLimit),
    #[error("the exact fibration invariants failed: {0}")]
    FibrationInvariant(&'static str),
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Polynomial(ParametricPolynomialError),
    #[error(transparent)]
    Factorization(MultivariateFactorizationError),
    #[error(transparent)]
    Shape(#[from] symrs_algebra::linear::normal_forms::MatrixShapeError),
    #[error(transparent)]
    Matrix(#[from] symrs_algebra::linear::matrix::RationalFunctionMatrixError),
    #[error(transparent)]
    Rational(#[from] symrs_algebra::RationalFunctionError),
}

impl From<ParametricPolynomialError> for PositiveGeometryError {
    fn from(error: ParametricPolynomialError) -> Self {
        match error {
            ParametricPolynomialError::Cancelled(e) => Self::Cancelled(e),
            ParametricPolynomialError::Coefficient(e) => Self::Rational(e),
            error => Self::Polynomial(error),
        }
    }
}

impl From<MultivariateFactorizationError> for PositiveGeometryError {
    fn from(error: MultivariateFactorizationError) -> Self {
        match error {
            MultivariateFactorizationError::Cancelled(e) => Self::Cancelled(e),
            error => Self::Factorization(error),
        }
    }
}
