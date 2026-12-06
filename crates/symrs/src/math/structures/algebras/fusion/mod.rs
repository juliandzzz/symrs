//! Exact fusion rings, modular and categorical data, and oriented two-dimensional TQFT.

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
    Matrix(#[from] crate::math::SymbolicMatrixError),
}
