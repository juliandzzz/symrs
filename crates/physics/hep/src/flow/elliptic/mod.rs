//! Exact elliptic cut periods and dimensionally regulated sunrise equations.

pub mod cuts;
mod factor;
mod operator;
mod quartic;
mod series;
mod sunrise;

use num_rational::BigRational;
use symrs::math::multivariate_ore;
use symrs::math::special::elliptic::SpecialEllipticError;
use symrs_algebra::{
    ParametricPolynomialError, PolynomialConversionError, RationalFunction, RationalFunctionError,
};
use symrs_core::ExprError;
use thiserror::Error;

pub use factor::PicardFuchsFactor;
pub use operator::PicardFuchsOperator;
pub use quartic::QuarticPeriods;
pub use series::{
    FrobeniusBasis, FrobeniusCenter, FrobeniusLimits, FrobeniusSeries, Local, LocalBasis,
    LocalSeries, algebraic_center,
};
pub use sunrise::{
    EqualMassSunrise, RegulatedFrobeniusSeries, SunriseSingularity, UnequalMassSunrise,
};

pub type Result<T> = std::result::Result<T, EllipticError>;

#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum EllipticError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("quartic branch points must be distinct over the coefficient field")]
    CollidingRoots,
    #[error("sunrise masses must be positive")]
    NonpositiveMass,
    #[error("the graph cubic is singular at the requested invariant")]
    SingularFiber,
    #[error("an isotrivial quartic has constant modulus")]
    ConstantModulus,
    #[error("kinematic, cut and regulator variables must be distinct")]
    AliasedVariables,
    #[error("a Picard–Fuchs operator must have positive order")]
    InvalidOrder,
    #[error("a first-order operator has no second solution")]
    NoSecondSolution,
    #[error("failed to factor the indicial polynomial")]
    IndicialFactorization,
    #[error(transparent)]
    Factorization(#[from] symrs_algebra::FactorizationError),
    #[error(transparent)]
    Kovacic(#[from] symrs::math::diffeq::KovacicError),
    #[error(transparent)]
    Dependence(#[from] symrs_algebra::linear::exact_field::FieldError<std::convert::Infallible>),
    #[error("the leading derivative coefficient must be nonzero")]
    ZeroLeadingCoefficient,
    #[error("the point is irregular or has a pole in the transformed source")]
    IrregularPoint,
    #[error("the indicial polynomial has roots outside the rationals")]
    IrrationalExponent,
    #[error("a nonzero Frobenius obstruction occurs at resonant degree {0}")]
    Resonance(usize),
    #[error("nome expansion requires a logarithmic Frobenius pair with exponent zero")]
    NomeNeedsLogarithm,
    #[error("Frobenius computation exceeded its limit for {0}")]
    LimitExceeded(&'static str),
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    #[error(transparent)]
    Extension(#[from] symrs_algebra::ExtensionError),
    #[error("expected an exact algebraic constant or center with no free variables")]
    InvalidCenter,
    #[error(transparent)]
    AlgebraicRoots(#[from] symrs::math::solving::algebraic_roots::AlgebraicRootsError),
    #[error("could not resolve all finite singular points over the coefficient field")]
    UnresolvedSingularPoints,
    #[error(transparent)]
    PoleFactorization(
        #[from] symrs_algebra::multivariate_factorization::MultivariateFactorizationError,
    ),
    #[error("specialize spectators before combining them with algebraic constants")]
    SpectatorExtension,
    #[error(
        "the indicial polynomial depends on spectators; use PicardFuchsOperator<AlgebraicScalar> for symbolic coefficients"
    )]
    ParametricIndicial,
    #[error(transparent)]
    Polynomial(#[from] PolynomialConversionError),
    #[error(transparent)]
    Parametric(#[from] ParametricPolynomialError),
    #[error(transparent)]
    Ore(#[from] multivariate_ore::Error),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Special(#[from] SpecialEllipticError),
}

impl From<symrs::math::AlgebraicScalarImportError> for EllipticError {
    fn from(error: symrs::math::AlgebraicScalarImportError) -> Self {
        Self::Ore(error.into())
    }
}

impl From<symrs::math::structures::algebraic_field::Error> for EllipticError {
    fn from(error: symrs::math::structures::algebraic_field::Error) -> Self {
        Self::Ore(error.into())
    }
}

fn integer(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}

fn scalar(n: i64) -> RationalFunction {
    RationalFunction::from_rational(integer(n))
}

#[cfg(test)]
mod tests;
