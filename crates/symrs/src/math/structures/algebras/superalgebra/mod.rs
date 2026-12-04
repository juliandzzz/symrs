//! Exact supermatrices, Lie superalgebras, and universal enveloping algebras.

mod berezinian;
mod casimir;
mod grassmann;
mod kac;
mod lie;
mod matrix;
mod pbw;
mod roots;

pub use grassmann::Grassmann;
pub use kac::WeightMultiplicities;
pub use lie::{LieSuperalgebra, SuperGenerator};
pub use matrix::SuperMatrix;
pub use pbw::{EnvelopingAlgebra, PbwPolynomial};
pub use roots::SuperRootSystem;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Parity {
    Even,
    Odd,
}

impl Parity {
    const fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Even, Self::Even) | (Self::Odd, Self::Odd) => Self::Even,
            _ => Self::Odd,
        }
    }

    const fn commute_sign(self, other: Self) -> i64 {
        match (self, other) {
            (Self::Odd, Self::Odd) => -1,
            _ => 1,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SuperalgebraError {
    #[error("invalid superalgebra data: {0}")]
    Invalid(&'static str),
    #[error(transparent)]
    RationalFunction(#[from] symrs_algebra::RationalFunctionError),
    #[error(transparent)]
    Matrix(#[from] crate::math::SymbolicMatrixError),
}
