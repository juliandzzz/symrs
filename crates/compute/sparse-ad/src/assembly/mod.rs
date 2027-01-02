//! Sparse global assembly for affine Galerkin forms and Cartesian stencils.
//! Matrix rows are tests, columns are trials, and residuals are `J u − b`.

mod finite_difference;
mod galerkin;
mod mesh;

use symrs::discretize::fem::FemError;
use symrs_core::{Cancelled, check_cancelled};
use thiserror::Error;

use crate::CsrMatrix;
use crate::ad::{SparsityError, SparsityPattern};
use crate::coloring::filled;
pub use finite_difference::{GridBoundary, assemble_stencil};
pub use galerkin::{FemAssembly, assemble_symbolic};
pub use mesh::{Neumann, SimplexMesh};

/// Invalid model data, unsupported numeric kernels or an interrupted assembly.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum AssemblyError {
    #[error(transparent)]
    Element(#[from] FemError),
    #[error(transparent)]
    Sparsity(#[from] SparsityError),
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error("element kernel: {0}")]
    Stage(String),
    #[error("assembly buffer size overflow or allocation failure")]
    Size,
    #[error("invalid mesh: {0}")]
    Mesh(&'static str),
    #[error("invalid boundary data: {0}")]
    Boundary(&'static str),
    #[error("wrong number of {0}")]
    Dimension(&'static str),
    #[error("nonfinite value or unrepresentable stencil coefficient")]
    Nonfinite,
}

/// A square CSR Jacobian and its load vector after boundary elimination.
#[derive(Clone, Debug)]
pub struct LinearSystem {
    pattern: SparsityPattern,
    values: Vec<f64>,
    rhs: Vec<f64>,
}

impl LinearSystem {
    /// Import a square system with sorted, duplicate-free columns in each CSR row.
    pub fn from_csr(matrix: CsrMatrix, rhs: Vec<f64>) -> Result<Self, AssemblyError> {
        let (values, columns, offsets, (rows, cols)) = matrix;
        if rows != cols || rows != rhs.len() {
            return Err(AssemblyError::Dimension(
                "square system rows or load entries",
            ));
        }
        if values.len() != columns.len() {
            return Err(AssemblyError::Dimension("CSR values"));
        }
        let pattern = SparsityPattern::from_csr(rows, cols, offsets, columns)?;
        ensure_finite(&values)?;
        ensure_finite(&rhs)?;
        Ok(Self {
            pattern,
            values,
            rhs,
        })
    }

    /// Sorted, duplicate-free columns and matching Jacobian values.
    pub fn jacobian(&self) -> (&SparsityPattern, &[f64]) {
        (&self.pattern, &self.values)
    }

    pub fn rhs(&self) -> &[f64] {
        &self.rhs
    }

    /// Export in the sparse-ad solver convention `(data, indices, indptr, shape)`.
    pub fn into_csr(self) -> (CsrMatrix, Vec<f64>) {
        let n = self.rhs.len();
        (
            (
                self.values,
                self.pattern.column_indices().to_vec(),
                self.pattern.row_offsets().to_vec(),
                (n, n),
            ),
            self.rhs,
        )
    }

    /// Evaluate `J u − b` including the prescribed-value equations.
    pub fn residual(&self, state: &[f64]) -> Result<Vec<f64>, AssemblyError> {
        if state.len() != self.rhs.len() {
            return Err(AssemblyError::Dimension("state entries"));
        }
        ensure_finite(state)?;
        let mut result: Vec<_> = self.rhs.iter().map(|b| -b).collect();
        self.add_product(state, &mut result)?;
        ensure_finite(&result)?;
        Ok(result)
    }

    pub(crate) fn add_product(&self, state: &[f64], result: &mut [f64]) -> Result<(), Cancelled> {
        for (row, value) in result.iter_mut().enumerate() {
            check_cancelled()?;
            let start = self.pattern.row_offsets()[row];
            for (&j, &a) in self.pattern.row(row).iter().zip(&self.values[start..]) {
                *value = a.mul_add(state[j], *value);
            }
        }
        Ok(())
    }

    // Eliminate constrained columns as well as rows, preserving symmetry and
    // shifting nonzero prescribed values to the free equations exactly once.
    fn eliminate(
        pattern: &SparsityPattern,
        values: &[f64],
        mut rhs: Vec<f64>,
        fixed: &[Option<f64>],
    ) -> Result<Self, AssemblyError> {
        ensure_finite(values)?;
        let n = rhs.len();
        let mut offsets = Vec::with_capacity(n + 1);
        let mut columns = Vec::new();
        let mut data = Vec::new();
        offsets.push(0);
        for (row, b) in rhs.iter_mut().enumerate() {
            check_cancelled()?;
            if let Some(value) = fixed[row] {
                *b = value;
                columns.push(row);
                data.push(1.0);
            } else {
                let start = pattern.row_offsets()[row];
                for (&j, &a) in pattern.row(row).iter().zip(&values[start..]) {
                    if let Some(value) = fixed[j] {
                        *b = (-a).mul_add(value, *b);
                    } else if a != 0.0 {
                        columns.push(j);
                        data.push(a);
                    }
                }
            }
            offsets.push(columns.len());
        }
        ensure_finite(&rhs)?;
        let pattern = SparsityPattern::from_csr(n, n, offsets, columns)?;
        Ok(Self {
            pattern,
            values: data,
            rhs,
        })
    }
}

fn constraints(n: usize, dirichlet: &[(usize, f64)]) -> Result<Vec<Option<f64>>, AssemblyError> {
    let mut fixed = filled(n, None)?;
    for &(dof, value) in dirichlet {
        check_cancelled()?;
        let slot = fixed.get_mut(dof).ok_or(AssemblyError::Boundary(
            "Dirichlet index outside the global system",
        ))?;
        if !value.is_finite() {
            return Err(AssemblyError::Nonfinite);
        }
        if slot.replace(value).is_some_and(|old| old != value) {
            return Err(AssemblyError::Boundary("conflicting Dirichlet values"));
        }
    }
    Ok(fixed)
}

fn ensure_finite(values: &[f64]) -> Result<(), AssemblyError> {
    for value in values {
        check_cancelled()?;
        if !value.is_finite() {
            return Err(AssemblyError::Nonfinite);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
