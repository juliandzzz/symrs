//! Exact fusion rings, modular and categorical data, and oriented two-dimensional TQFT.

use std::convert::Infallible;
use symrs_algebra::linear::{exact_field::FieldError, normal_forms::MatrixShapeError};

mod braiding;
mod category;
mod cyclotomic;
mod frobenius;
mod modular;
mod perron;
mod ring;

pub use braiding::{BraidedFusionCategory, RSymbol};
pub use category::{FSymbol, FusionCategory};
pub use frobenius::FrobeniusAlgebra2D;
pub use modular::ModularData;
pub use ring::FusionRing;

#[derive(Debug, thiserror::Error)]
pub enum FusionError {
    #[error("invalid fusion data: {0}")]
    Invalid(&'static str),
    #[error(transparent)]
    Extension(#[from] symrs_algebra::ExtensionError),
    #[error(transparent)]
    Expression(#[from] symrs_core::ExprError),
    #[error(transparent)]
    Shape(#[from] MatrixShapeError),
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
}

impl From<Infallible> for FusionError {
    fn from(never: Infallible) -> Self {
        match never {}
    }
}

impl<E: Into<FusionError>> From<FieldError<E>> for FusionError {
    fn from(error: FieldError<E>) -> Self {
        match error {
            FieldError::Cancelled(reason) => Self::Cancelled(reason),
            FieldError::Shape(shape) => Self::Shape(shape),
            FieldError::Arithmetic(error) => error.into(),
            FieldError::NonUnit => Self::Invalid("noninvertible fusion coefficient"),
        }
    }
}
