//! Sparse linearization and numerical kernels for implicit Euler–Lagrange dynamics.

use symrs::{Expr, Symbol};
use symrs_sparse_ad::{
    ad::{SparseAdError, SparseBatchError, SparseMatrix, sparse_hessian, sparse_jacobian},
    kernel::{KernelError, KernelLanguage, SparseKernel, SparseStorage},
};
use thiserror::Error;

use super::{LagrangianSystem, MechanicsError};

/// Failure to derive, differentiate, or lower a mechanical model.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum DynamicsError {
    #[error(transparent)]
    Mechanics(#[from] MechanicsError),
    #[error(transparent)]
    SparseAd(#[from] SparseAdError),
    #[error(transparent)]
    Kernel(#[from] KernelError),
    #[error(transparent)]
    Batch(#[from] SparseBatchError),
}

impl LagrangianSystem {
    /// Star-colored Hessian of `L` in the supplied variable order. Pass the
    /// velocities for the mass matrix or positions and velocities for all blocks.
    ///
    /// # Errors
    /// Returns an error for repeated variables, failed AD, or exceeded AD limits.
    pub fn sparse_lagrangian_hessian(
        &self,
        variables: &[Symbol],
    ) -> Result<SparseMatrix, DynamicsError> {
        Ok(sparse_hessian(self.lagrangian(), variables)?)
    }

    /// Column-colored Jacobian of `d/dt ∂L/∂q̇ − ∂L/∂q − applied` in CSR order.
    /// Rows follow coordinate declarations; columns follow `variables`, which
    /// may include accelerations, time, or parameters as well as state variables.
    ///
    /// # Errors
    /// Returns an error if residual construction or sparse differentiation fails.
    pub fn sparse_dynamics_jacobian(
        &self,
        applied: &[Expr],
        variables: &[Symbol],
    ) -> Result<SparseMatrix, DynamicsError> {
        Ok(sparse_jacobian(&self.euler_lagrange(applied)?, variables)?)
    }

    /// Emits scalar and batch kernels for the Euler–Lagrange residual vector,
    /// not its Jacobian. Every coordinate has an output, including zero rows.
    /// Batch inputs and outputs are contiguous by variable and coordinate,
    /// respectively, as in [`SparseMatrix::emit_kernel`].
    ///
    /// # Errors
    /// Returns an error for invalid forces, names, missing or duplicate inputs,
    /// unsupported expressions or guards, or exceeded backend limits.
    pub fn emit_dynamics_kernel(
        &self,
        applied: &[Expr],
        variables: &[Symbol],
        name: &str,
        language: KernelLanguage,
    ) -> Result<SparseKernel, DynamicsError> {
        let residuals = self.dynamics_column(applied)?;
        Ok(residuals.emit_kernel(variables, name, language, SparseStorage::Csr)?)
    }

    /// Evaluates Euler–Lagrange residuals on a column-major grid. Supply one
    /// equally long column per variable; no columns denote one constant point.
    /// The output is indexed by coordinate, then by point. Large sweeps use
    /// Rayon through [`SparseMatrix::eval_batch_columns_f64`].
    ///
    /// # Errors
    /// Returns an error for invalid forces, malformed grids, unsupported
    /// expressions (including guards), or exceeded evaluation limits.
    pub fn eval_dynamics_batch(
        &self,
        applied: &[Expr],
        variables: &[Symbol],
        columns: &[&[f64]],
    ) -> Result<Vec<Vec<f64>>, DynamicsError> {
        Ok(self
            .dynamics_column(applied)?
            .eval_batch_columns_f64(variables, columns)?)
    }

    fn dynamics_column(&self, applied: &[Expr]) -> Result<SparseMatrix, DynamicsError> {
        Ok(SparseMatrix::column(self.euler_lagrange(applied)?)?)
    }
}
