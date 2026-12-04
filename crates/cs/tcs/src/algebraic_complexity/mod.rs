//! Exact partial-derivative, Jacobian, and tensor rank methods.

mod jacobian;
mod partials;
mod tensor;
mod waring;

pub use jacobian::*;
pub use partials::*;
pub use tensor::*;
pub use waring::*;

use symrs_algebra::{PolynomialError, RationalFunctionMatrixError};

use crate::{TcsError, TcsLimits};

struct ExactWork {
    limits: TcsLimits,
    used: usize,
}

impl ExactWork {
    fn new(limits: TcsLimits) -> Self {
        Self { limits, used: 0 }
    }

    fn require_space(&self, states: usize) -> Result<(), TcsError> {
        self.limits.require_states(states)
    }

    fn charge_matrix(&mut self, rows: usize, columns: usize) -> Result<(), TcsError> {
        self.limits.require_matrix(rows, columns)?;
        self.charge(&[rows, columns])
    }

    fn charge(&mut self, factors: &[usize]) -> Result<(), TcsError> {
        if factors.contains(&0) {
            return Ok(());
        }
        let work = factors
            .iter()
            .try_fold(1usize, |n, &factor| n.checked_mul(factor));
        let total = work
            .and_then(|n| self.used.checked_add(n))
            .ok_or(TcsError::LimitExceeded("exact algebraic work"))?;
        self.limits.require_work(total)?;
        self.used = total;
        Ok(())
    }

    fn charge_elimination(&mut self, rows: usize, columns: usize) -> Result<(), TcsError> {
        self.limits.require_matrix(rows, columns)?;
        self.charge(&[
            rows.max(1),
            columns.max(1),
            rows.min(columns).saturating_add(1),
        ])
    }
}

fn matrix_error(error: RationalFunctionMatrixError) -> TcsError {
    match error {
        RationalFunctionMatrixError::DimensionOverflow { .. } => {
            TcsError::LimitExceeded("exact matrix dimensions")
        }
        _ => TcsError::Unsupported("exact matrix backend rejected the operation"),
    }
}

fn polynomial_error(error: PolynomialError) -> TcsError {
    match error {
        PolynomialError::ExponentOverflow => TcsError::LimitExceeded("polynomial exponent range"),
        _ => TcsError::Unsupported("exact polynomial backend rejected the operation"),
    }
}

#[cfg(test)]
mod tests;
