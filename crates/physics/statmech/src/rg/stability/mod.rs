//! Exact spectra of fixed-point linearizations. The RG convention is `β = μ dg/dμ`:
//! positive real parts are infrared-attractive; zero real part is inconclusive.

use super::flow::{RgError, RgFlow};
use symrs::{SymbolicExprMatrix, SymbolicMatrixError};
use symrs_algebra::{
    RationalFunction, RationalFunctionError, RationalFunctionMatrix, RationalFunctionMatrixError,
};
use symrs_core::{Expr, Symbol};
use thiserror::Error;

#[derive(Clone, Debug)]
pub struct FixedPointStability {
    derivative: RationalFunctionMatrix,
}

#[derive(Debug, Error)]
pub enum StabilityError {
    #[error("coordinate vector is not a fixed point: beta component {component} does not vanish")]
    NotFixed { component: usize },
    #[error("spectral variable already occurs in the stability matrix")]
    SpectralConflict,
    #[error(transparent)]
    Flow(#[from] RgError),
    #[error(transparent)]
    Field(#[from] RationalFunctionError),
    #[error(transparent)]
    Matrix(#[from] RationalFunctionMatrixError),
    #[error(transparent)]
    Roots(#[from] SymbolicMatrixError),
}

impl FixedPointStability {
    /// Linearize at an exact zero of the supplied beta polynomials. For formal epsilon
    /// series, use the order-by-order linearizations in [`super::flow`] instead.
    pub fn analyze(flow: &RgFlow, point: &[RationalFunction]) -> Result<Self, StabilityError> {
        if let Some(component) = flow.beta_at(point)?.iter().position(|v| !v.is_zero()) {
            return Err(StabilityError::NotFixed { component });
        }
        Ok(Self {
            derivative: flow.stability_matrix_at(point)?,
        })
    }

    /// Exact Jacobian of the beta functions at the fixed point.
    #[must_use]
    pub fn linearization(&self) -> &RationalFunctionMatrix {
        &self.derivative
    }

    /// `det(ωI − ∂β/∂g)` over the parameter field. Roots with their orders are the
    /// complete spectrum with algebraic multiplicity, even when radicals do not exist.
    pub fn characteristic_polynomial(
        &self,
        omega: &Symbol,
    ) -> Result<RationalFunction, StabilityError> {
        let n = self.derivative.rows();
        let indeterminate = RationalFunction::variable(omega.clone());
        let mut entries = Vec::with_capacity(n * n);
        for (i, coefficient) in self.derivative.entries().iter().enumerate() {
            if coefficient.numerator().variables().contains(omega)
                || coefficient.denominator().variables().contains(omega)
            {
                return Err(StabilityError::SpectralConflict);
            }
            entries.push(if i / n == i % n {
                indeterminate.sub(coefficient)?
            } else {
                coefficient.neg()
            });
        }
        Ok(RationalFunctionMatrix::new(n, n, entries)?.determinant()?)
    }

    /// Explicit eigenvalues and algebraic multiplicities where the matrix solver can
    /// factor the characteristic polynomial into supported radical factors.
    pub fn eigenvalues(&self, omega: &Symbol) -> Result<Vec<(Expr, usize)>, StabilityError> {
        let rows = self
            .derivative
            .iter_rows()
            .map(|r| r.iter().map(RationalFunction::to_expr).collect())
            .collect::<Result<_, _>>()?;
        Ok(SymbolicExprMatrix::from_rows(rows)?.eigenvalues(omega)?)
    }
}

#[cfg(test)]
mod tests;
