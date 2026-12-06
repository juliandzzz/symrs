//! Exact positive Grassmannians, canonical forms and twisted intersections.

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
    #[error(
        "coupled twist requires two distinct coordinates and nonzero polynomial factors in those coordinates"
    )]
    CoupledCoordinates,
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
    #[error("the exact fibration invariants failed: {0}")]
    FibrationInvariant(&'static str),
    #[error(transparent)]
    Extension(#[from] symrs_algebra::extension::ExtensionError),
    #[error(transparent)]
    Matrix(#[from] symrs_algebra::linear::matrix::RationalFunctionMatrixError),
    #[error(transparent)]
    Rational(#[from] symrs_algebra::RationalFunctionError),
}
