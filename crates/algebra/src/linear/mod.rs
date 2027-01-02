//! Scalar operations, errors and work accounting shared by exact matrix kernels.

use symrs_core::{Cancelled, check_cancelled};
use thiserror::Error;

pub mod charpoly;
mod dense_matrix;
pub mod dense_modular;
pub mod exact_field;
pub mod exact_ldl;
pub mod fraction_free;
pub mod matrix;
mod modular_solve;
pub mod normal_forms;
pub mod numeric;
pub mod online_basis;
pub mod sparse_matrix;
pub mod sparse_zp64;

pub use crate::lattice;
pub use dense_matrix::{DenseMatrix, MatrixShapeError, MatrixView, MatrixViewMut};
pub use exact_field::checked_rational::CheckedRational;
pub use exact_field::{CanonicalField, MatrixField};
pub use fraction_free::{CanonicalRing, ExactDivRing, FieldRing, RingContext};
pub use modular_solve::{ModularSolveLimits, ProjectedRationalProbe, SparseRationalProbePlan};
pub use sparse_matrix::{
    solve_sparse_rational_modular, solve_sparse_rational_modular_with_limits,
    solve_sparse_rational_modular_with_primes,
};

/// Scalar operations in a runtime field. `is_zero` is a cheap, sound zero
/// test: false may mean unknown. Symbolic contexts must then override
/// `try_is_zero` to decide or report the obstruction, never guess a pivot.
pub trait FieldContext<T> {
    type Error;

    fn zero(&self) -> T;
    fn one(&self) -> T;
    fn is_zero(&self, x: &T) -> bool;
    fn add(&self, x: &T, y: &T) -> Result<T, Self::Error> {
        self.sub(x, &self.neg(y))
    }
    fn sub(&self, x: &T, y: &T) -> Result<T, Self::Error>;
    fn mul(&self, x: &T, y: &T) -> Result<T, Self::Error>;
    fn neg(&self, x: &T) -> T;
    fn try_inv(&self, x: &T) -> Option<T>;

    /// `Ok(false)` is a proof of nonzero, not merely failure to prove zero.
    fn try_is_zero(&self, x: &T) -> Result<bool, Self::Error> {
        Ok(self.is_zero(x))
    }

    /// `Ok(None)` means a proven nonunit. Return `Err` for an inconclusive
    /// probe, exhausted computation, or other domain-specific failure.
    fn try_inverse(&self, x: &T) -> Result<Option<T>, Self::Error> {
        Ok(self.try_inv(x))
    }
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum FieldError<E> {
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error(transparent)]
    Shape(#[from] MatrixShapeError),
    #[error("coefficient operation failed: {0}")]
    Arithmetic(E),
    #[error("pivot is not invertible or division is not exact")]
    NonUnit,
}

/// Optional operation budget. Units are kernel-local work estimates (e.g.
/// row widths); a meter may stop the computation by requesting cancellation.
pub trait WorkMeter {
    fn charge(&mut self, work: usize) -> Result<(), Cancelled>;
}

impl<M: FnMut(usize) -> Result<(), Cancelled>> WorkMeter for M {
    fn charge(&mut self, work: usize) -> Result<(), Cancelled> {
        self(work)
    }
}

/// The default meter has no state and generates no budget bookkeeping.
#[derive(Clone, Copy, Debug, Default)]
pub struct CancelOnly;

impl WorkMeter for CancelOnly {
    #[inline]
    fn charge(&mut self, _: usize) -> Result<(), Cancelled> {
        Ok(())
    }
}

#[inline]
fn checkpoint(meter: &mut impl WorkMeter, work: usize) -> Result<(), Cancelled> {
    check_cancelled()?;
    meter.charge(work)
}

/// Optional storage observations; normal elimination never scans the workspace.
struct EntryProfile<'a, T> {
    pub counts: &'a mut Vec<usize>,
    pub size: fn(&T) -> usize,
}

fn dense_entry_count<T>(rows: usize, columns: usize) -> Option<usize> {
    let count = rows.checked_mul(columns)?;
    std::alloc::Layout::array::<T>(count).ok()?;
    Some(count)
}
