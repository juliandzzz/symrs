//! Exact elliptic cut periods and dimensionally regulated sunrise equations.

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

pub use operator::PicardFuchsOperator;
pub use quartic::QuarticPeriods;
pub use series::{FrobeniusBasis, FrobeniusCenter, FrobeniusLimits, FrobeniusSeries};
pub use sunrise::{EqualMassSunrise, RegulatedFrobeniusSeries, SunriseSingularity};

pub type Result<T> = std::result::Result<T, EllipticError>;

#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum EllipticError {
    #[error("quartic branch points must be distinct over the coefficient field")]
    CollidingRoots,
    #[error("an isotrivial quartic has constant modulus")]
    ConstantModulus,
    #[error("kinematic, cut and regulator variables must be distinct")]
    AliasedVariables,
    #[error("the leading coefficient of a second-order operator must be nonzero")]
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

fn integer(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}

fn scalar(n: i64) -> RationalFunction {
    RationalFunction::from_rational(integer(n))
}

#[cfg(test)]
mod tests;
