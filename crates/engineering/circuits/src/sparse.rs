//! Real modified nodal residuals and graph-colored sparse linearization.

use std::collections::BTreeSet;

use symrs_core::{Expr, Symbol};
use symrs_sparse_ad::{
    ad::{MAX_DIMENSION, SparseAdError, SparseMatrix, SparsityError, sparse_jacobian},
    kernel::{KernelError, KernelLanguage, SparseKernel, SparseStorage},
};
use thiserror::Error;

use crate::{
    CircuitError, Drive, MAX_COMPONENTS, Netlist, Port, Probe, Stamps, has_imaginary_unit, signed,
};

/// Nominal equations `F(x, p) = 0` and the CSR matrix `[∂F/∂x | ∂F/∂p]`.
/// The parameter block is a partial derivative at fixed state. For a regular
/// solution, solve `F_x dx/dp = -F_p` to obtain total state sensitivities.
#[derive(Clone, Debug)]
pub struct SparseMna {
    residuals: Vec<Expr>,
    jacobian: SparseMatrix,
    inputs: Vec<Symbol>,
}

/// Invalid coordinates, current injections or sparse derivatives.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum MnaError {
    #[error("expected {expected} MNA state symbols, got {actual}")]
    StateCount { expected: usize, actual: usize },
    #[error("MNA state {0} collides with the Laplace variable or a netlist expression")]
    StateCollision(Symbol),
    #[error("a nonlinear current must span distinct terminals")]
    CoincidentTerminals,
    #[error("real MNA kernels cannot represent an imaginary current or source")]
    NonRealDrive,
    #[error(transparent)]
    Circuit(#[from] CircuitError),
    #[error(transparent)]
    Differentiation(#[from] SparseAdError),
}

impl Netlist {
    /// Positional MNA layout: non-ground node voltages by label, then explicit
    /// branch currents by name (voltage constraints and sensed currents).
    pub fn mna_unknowns(&self) -> impl Iterator<Item = Probe<'_>> {
        let voltages = self
            .nodes
            .keys()
            .map(|&node| Probe::Voltage(Port::grounded(node)));
        let currents = self
            .branches
            .iter()
            .filter_map(|(name, branch)| branch.current.map(|_| Probe::Current(name)));
        voltages.chain(currents)
    }

    /// Stamp the nominal netlist without solving it or constructing a dense matrix.
    /// Supply fresh state names in [`Self::mna_unknowns`] order. Each extra current
    /// flows from the positive to the negative terminal of an existing port and
    /// may depend on the states, e.g. `g * (v1 - v2)^3`. No new node is introduced.
    /// Pass an empty parameter slice for a state Jacobian alone.
    ///
    /// # Errors
    /// Rejects overlapping coordinates, invalid ports, explicitly complex drives,
    /// more than [`MAX_COMPONENTS`] total branches, and sparse AD failures.
    pub fn sparse_mna(
        &self,
        states: &[Symbol],
        parameters: &[Symbol],
        currents: &[(Port, Expr)],
    ) -> Result<SparseMna, MnaError> {
        if states.len() != self.order {
            return Err(MnaError::StateCount {
                expected: self.order,
                actual: states.len(),
            });
        }
        let cols = states.len() + parameters.len();
        if cols > MAX_DIMENSION {
            return Err(SparseAdError::from(SparsityError::Dimension {
                rows: self.order,
                cols,
            })
            .into());
        }
        if currents.len() > MAX_COMPONENTS - self.branches.len() {
            return Err(CircuitError::ComponentLimit.into());
        }
        let residuals = self.mna_residuals(states, currents)?;
        let mut inputs: Vec<_> = states.iter().chain(parameters).cloned().collect();
        let jacobian = sparse_jacobian(&residuals, &inputs)?;
        let mut other: BTreeSet<_> = residuals.iter().flat_map(Expr::free_symbols_iter).collect();
        for symbol in &inputs {
            other.remove(symbol);
        }
        inputs.extend(other.into_iter().cloned());
        Ok(SparseMna {
            residuals,
            jacobian,
            inputs,
        })
    }

    fn mna_residuals(
        &self,
        states: &[Symbol],
        currents: &[(Port, Expr)],
    ) -> Result<Vec<Expr>, MnaError> {
        let stamps = self.stamps(Drive::Nominal);
        stamps.check_states(&self.laplace, states)?;
        let mut rows = stamps.residual_terms(states)?;
        for (port, current) in currents {
            if port.positive == port.negative {
                return Err(MnaError::CoincidentTerminals);
            }
            self.validate_probe(Probe::Voltage(*port))?;
            if has_imaginary_unit(current) {
                return Err(MnaError::NonRealDrive);
            }
            for (row, sign) in self.incidence(*port) {
                rows[row].push(signed(current, sign));
            }
        }
        Ok(rows.into_iter().map(Expr::add).collect())
    }
}

impl SparseMna {
    /// Kirchhoff current balances and branch constraints in MNA order.
    pub fn residuals(&self) -> &[Expr] {
        &self.residuals
    }

    /// Colored derivative matrix. Its first `residuals().len()` columns are states.
    pub fn jacobian(&self) -> &SparseMatrix {
        &self.jacobian
    }

    /// Kernel input order: states, sensitivity parameters, then remaining free
    /// symbols of the residuals in symbol order.
    pub fn inputs(&self) -> &[Symbol] {
        &self.inputs
    }

    /// Emit scalar and batch kernels for the stored Jacobian and sensitivity
    /// entries using [`Self::inputs`] and the [`SparseMatrix::emit_kernel`] ABI.
    ///
    /// # Errors
    /// Unsupported guards, expressions, invalid identifiers and kernel limits
    /// are reported by the sparse emitter.
    pub fn emit_kernel(
        &self,
        name: &str,
        language: KernelLanguage,
        storage: SparseStorage,
    ) -> Result<SparseKernel, KernelError> {
        self.jacobian
            .emit_kernel(&self.inputs, name, language, storage)
    }
}

impl Stamps {
    fn check_states(&self, laplace: &Symbol, states: &[Symbol]) -> Result<(), MnaError> {
        let states: BTreeSet<_> = states.iter().collect();
        let symbols = self
            .lhs
            .iter()
            .chain(&self.rhs)
            .flat_map(|(_, _, value)| value.free_symbols_iter());
        if let Some(symbol) = std::iter::once(laplace)
            .chain(symbols)
            .find(|s| states.contains(s))
        {
            return Err(MnaError::StateCollision(symbol.clone()));
        }
        Ok(())
    }

    fn residual_terms(self, states: &[Symbol]) -> Result<Vec<Vec<Expr>>, MnaError> {
        let mut rows = vec![Vec::new(); states.len()];
        for (row, col, coefficient) in self.lhs {
            rows[row].push(Expr::mul([coefficient, Expr::from(states[col].clone())]));
        }

        for (row, _, value) in self.rhs {
            if has_imaginary_unit(&value) {
                return Err(MnaError::NonRealDrive);
            }
            rows[row].push(signed(&value, -1));
        }
        Ok(rows)
    }
}
