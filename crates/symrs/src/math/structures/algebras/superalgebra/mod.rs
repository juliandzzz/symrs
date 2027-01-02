//! Exact supermatrices, Lie superalgebras, and universal enveloping algebras.

use symrs_algebra::linear::{exact_field::FieldError, normal_forms::MatrixShapeError};

mod grassmann;
mod lie;
mod matrix;
mod pbw;

pub use grassmann::Grassmann;
pub use lie::{LieSuperalgebra, SuperGenerator, SuperRootSystem, WeightMultiplicities};
pub use matrix::SuperMatrix;
pub use pbw::{EnvelopingAlgebra, PbwPolynomial};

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
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error(transparent)]
    Shape(#[from] MatrixShapeError),
    #[error("invalid superalgebra data: {0}")]
    Invalid(&'static str),
    #[error(transparent)]
    RationalFunction(#[from] symrs_algebra::RationalFunctionError),
    #[error(transparent)]
    Matrix(#[from] crate::math::SymbolicMatrixError),
}

impl From<FieldError<SuperalgebraError>> for SuperalgebraError {
    fn from(error: FieldError<Self>) -> Self {
        match error {
            FieldError::Cancelled(reason) => Self::Cancelled(reason),
            FieldError::Shape(shape) => Self::Shape(shape),
            FieldError::Arithmetic(error) => error,
            FieldError::NonUnit => Self::Invalid("noninvertible Grassmann element"),
        }
    }
}
