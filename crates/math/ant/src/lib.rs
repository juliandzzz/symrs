//! Computational algebraic number theory, p-adic numbers, Galois theory, elliptic curves over Q, and modular forms.
//!
//! Exact results are distinguished from numerical approximations and from
//! searches that exhaust their configured resource limits.
//!
//! # Example
//!
//! ```
//! use num_bigint::BigInt;
//! use symrs_ant::number_field::{NumberField, class_group::class_group};
//!
//! let k = NumberField::new([5, 0, 1].into_iter().map(BigInt::from).collect())?;
//! assert_eq!(k.discriminant(), &BigInt::from(-20));
//! assert_eq!(class_group(&k)?.invariant_factors(), &[BigInt::from(2)]);
//! # Ok::<(), symrs_ant::AntError>(())
//! ```

use std::convert::Infallible;
use symrs_algebra::linear::exact_field::FieldError;

mod certification;
pub mod class_field;
pub mod diophantine;
pub mod elliptic;
pub mod galois;
pub mod kedlaya;
pub mod modular;
pub mod number_field;
pub mod padic;
pub mod prelude;
pub mod relations;

/// A failure to validate inputs or finish a certified computation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AntError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("invalid input: {0}")]
    InvalidInput(&'static str),
    #[error("resource limit: {0}")]
    ResourceLimit(&'static str),
    #[error("unsupported operation: {0}")]
    Unsupported(&'static str),
    #[error("modulus {0} is not prime")]
    NotPrime(u64),
    #[error("arithmetic failed: {0}")]
    Arithmetic(&'static str),
    #[error(transparent)]
    Numeric(#[from] symrs_algebra::high_precision::HighPrecisionError),
}

impl From<FieldError<Infallible>> for AntError {
    fn from(error: FieldError<Infallible>) -> Self {
        match error {
            FieldError::Cancelled(reason) => Self::Cancelled(reason),
            FieldError::Shape(_) => Self::Arithmetic("invalid exact matrix shape"),
            FieldError::NonUnit => Self::Arithmetic("noninvertible matrix pivot"),
            FieldError::Arithmetic(never) => match never {},
        }
    }
}

impl From<symrs_algebra::ball::Error> for AntError {
    fn from(error: symrs_algebra::ball::Error) -> Self {
        use symrs_algebra::ball::Error;
        match error {
            Error::Cancelled(reason) => Self::Cancelled(reason),
            Error::Limit(reason) => Self::ResourceLimit(reason),
            Error::Domain(reason) => Self::Arithmetic(reason),
            Error::DimensionMismatch => Self::Arithmetic("invalid interval matrix shape"),
            Error::NoCertificate => Self::Arithmetic("inconclusive interval certificate"),
            _ => Self::Arithmetic("invalid interval evaluation"),
        }
    }
}

/// Result of a computational number theory operation.
pub type Result<T> = std::result::Result<T, AntError>;
