//! Symbolic arrays mapped over affine windows of a decision and parameter buffer.
//!
//! For a stage gather `P_k` and scalar stage cost `f`, the Hessian of the sum
//! is `Σ P_kᵀ H(f) P_k`. The Jacobian of vector outputs stacks `J(f) P_k`.
//! Both derivatives are colored **locally**, before `k` has a value. Only a
//! solver requesting global CSR needs the horizon-sized scatter table.

mod array;
#[cfg(test)]
mod benchmarks;
#[cfg(test)]
mod models;
mod scatter;
#[cfg(test)]
mod tests;

use std::{alloc::Layout, collections::BTreeSet};

use symrs::math::SymbolicMatrixError;
use symrs_core::{Cancelled, Expr, Symbol, check_cancelled};
use thiserror::Error;

use crate::ad::{
    SparseAdError, SparseMatrix, SparsityError, SparsityPattern, bounded_free_symbols,
    sparse_hessian, sparse_jacobian,
};

pub use array::StageArray;
pub use scatter::ScatterPlan;
pub use symrs::numerics::eval_engine::stage::{StageInput, StageProgram};

/// One local symbolic function and its affine argument bindings, independent of horizon length.
pub struct StageMap {
    variables: Vec<Symbol>,
    inputs: Vec<StageInput>,
    active: Vec<usize>,
    outputs: Vec<Expr>,
    stages: usize,
    decisions: usize,
}

/// A map of one exact sparse derivative. No global sparse entries have been allocated.
pub struct MappedDerivative<'a> {
    map: &'a StageMap,
    local: SparseMatrix,
    rows: Rows,
}

/// Invalid symbolic arrays, affine layouts, differentiation or scatter operations.
#[derive(Debug, Error)]
pub enum StageError {
    #[error(transparent)]
    Array(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Ad(#[from] SparseAdError),
    #[error(transparent)]
    Sparsity(#[from] SparsityError),
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error("expected one affine load per stage variable")]
    BindingCount,
    #[error("unbound stage symbol {0:?}")]
    Unbound(Symbol),
    #[error("affine load for {0:?} crosses from decisions to parameters")]
    MixedRole(Symbol),
    #[error("stage buffer length overflow or allocation failure")]
    Size,
    #[error("the Hessian requires one scalar cost per stage")]
    NonScalar,
    #[error("expected {local} local and {global} global sparse values")]
    ScatterSize { local: usize, global: usize },
    #[error("nonfinite value while accumulating global sparse slot {0}")]
    NonFinite(usize),
}

impl StageMap {
    /// Bind one array expression to `stages` windows. At stage `k`, variable `i`
    /// reads `inputs[i].offset + k * inputs[i].stride`. The first `decisions`
    /// slots of the flat buffer are differentiated; the rest are parameters
    /// (e.g. references or multipliers). A load must stay in one partition.
    /// Loads may alias, overlap adjacent windows, or broadcast with stride zero.
    pub fn new(
        variables: &[Symbol],
        outputs: &StageArray,
        inputs: &[StageInput],
        stages: usize,
        decisions: usize,
    ) -> Result<Self, StageError> {
        check_cancelled()?;
        if variables.len() != inputs.len() {
            return Err(StageError::BindingCount);
        }
        SparsityPattern::check_dimensions(decisions, decisions)?;
        let mut active = Vec::new();
        let mut bound = BTreeSet::new();
        for (i, (variable, input)) in variables.iter().zip(inputs).enumerate() {
            check_cancelled()?;
            if !bound.insert(variable) {
                return Err(SparseAdError::DuplicateVariable(variable.clone()).into());
            }
            if let Some(k) = stages.checked_sub(1) {
                let last = k
                    .checked_mul(input.stride)
                    .and_then(|d| d.checked_add(input.offset))
                    .ok_or(StageError::Size)?;
                Layout::array::<f64>(last.checked_add(1).ok_or(StageError::Size)?)
                    .map_err(|_| StageError::Size)?;
                if input.offset < decisions && last >= decisions {
                    return Err(StageError::MixedRole(variable.clone()));
                }
            }
            if input.offset < decisions {
                active.push(i);
            }
        }
        let outputs = outputs.expressions()?;
        mapped_len(stages, outputs.len())?;
        for symbol in bounded_free_symbols(&outputs)? {
            if !bound.contains(&symbol) {
                return Err(StageError::Unbound(symbol));
            }
        }
        Ok(Self {
            variables: variables.to_vec(),
            inputs: inputs.to_vec(),
            active,
            outputs,
            stages,
            decisions,
        })
    }

    /// Borrow the simplified stage outputs in row-major order.
    pub fn local_outputs(&self) -> &[Expr] {
        &self.outputs
    }

    /// Lower the primal map to a single stage loop, with row-major stores within stages.
    pub fn compile(&self) -> Result<StageProgram, String> {
        StageProgram::compile(&self.variables, &self.outputs, &self.inputs, self.stages)
    }

    /// The column-colored Jacobian of all outputs in stage-major order.
    pub fn jacobian(&self) -> Result<MappedDerivative<'_>, StageError> {
        let local = sparse_jacobian(&self.outputs, &self.active_variables())?;
        self.mapped(local, Rows::Stacked)
    }

    /// Full symmetric star-colored Hessian of the sum of scalar stage outputs.
    /// For a Lagrangian, supply the local cost plus multiplier-weighted residuals.
    pub fn hessian(&self) -> Result<MappedDerivative<'_>, StageError> {
        let [cost] = self.outputs.as_slice() else {
            return Err(StageError::NonScalar);
        };
        let local = sparse_hessian(cost, &self.active_variables())?;
        self.mapped(local, Rows::Decisions)
    }

    fn active_variables(&self) -> Vec<Symbol> {
        self.active
            .iter()
            .map(|&i| self.variables[i].clone())
            .collect()
    }

    fn mapped(&self, local: SparseMatrix, rows: Rows) -> Result<MappedDerivative<'_>, StageError> {
        let local = local.without_exact_zeros()?;
        mapped_len(self.stages, local.values().len())?;
        Ok(MappedDerivative {
            map: self,
            local,
            rows,
        })
    }
}

impl MappedDerivative<'_> {
    /// Exact local CSR; columns follow declaration order, omitting parameters.
    pub fn local(&self) -> &SparseMatrix {
        &self.local
    }

    /// Lower the local CSR values to a single loop. Missing entries denote zero
    /// on the domain of the source; an empty derivative does not evaluate it.
    pub fn compile(&self) -> Result<StageProgram, String> {
        StageProgram::compile(
            &self.map.variables,
            self.local.values(),
            &self.map.inputs,
            self.map.stages,
        )
    }

    /// Materialize only the sparse global layout, once per horizon. No global
    /// symbolic expressions, coloring or code expansion are required.
    pub fn scatter_plan(&self) -> Result<ScatterPlan, StageError> {
        check_cancelled()?;
        let map = self.map;
        let pattern = self.local.pattern();
        let rows = match self.rows {
            Rows::Stacked => map.stages * pattern.rows(),
            Rows::Decisions => map.decisions,
        };
        let count = map.stages * self.local.values().len();
        // Precompute only active lanes. Traversing every local row in every
        // window would make a mostly linear cost pay for the dense dimension
        // again at every step, even with a single Hessian entry.
        let decision = |i: usize| map.inputs[map.active[i]];
        let mut lanes = Vec::new();
        lanes
            .try_reserve_exact(self.local.values().len())
            .map_err(|_| StageError::Size)?;
        for r in 0..pattern.rows() {
            check_cancelled()?;
            let row = match self.rows {
                Rows::Stacked => StageInput {
                    offset: r,
                    stride: pattern.rows(),
                },
                Rows::Decisions => decision(r),
            };
            for &c in pattern.row(r) {
                check_cancelled()?;
                lanes.push((row, decision(c)));
            }
        }
        let entries = (0..map.stages).flat_map(|k| {
            let slot = move |input: StageInput| input.offset + k * input.stride;
            lanes.iter().map(move |&(row, col)| (slot(row), slot(col)))
        });
        ScatterPlan::build(rows, map.decisions, count, entries)
    }
}

enum Rows {
    Stacked,
    Decisions,
}

fn mapped_len(stages: usize, width: usize) -> Result<usize, StageError> {
    let count = stages.checked_mul(width).ok_or(StageError::Size)?;
    Layout::array::<f64>(count).map_err(|_| StageError::Size)?;
    Ok(count)
}
