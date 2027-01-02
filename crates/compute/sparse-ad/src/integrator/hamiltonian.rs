//! Canonical kick–drift splitting of autonomous separable Hamiltonians.

use std::collections::BTreeSet;

use symrs::math::{OptimizedProgram, optimize_for_evaluation_with_variables};
use symrs_core::{Expr, Symbol};

use super::{IntegratorError, evaluate, finite, validate_state, validate_step};
use crate::ad::sparse_gradient;

/// Selects the fixed-step symplectic map for a [`SeparableHamiltonian`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SymplecticMethod {
    /// Second-order kick–drift–kick Störmer–Verlet.
    StormerVerlet,
    /// Fourth-order Yoshida composition of three Störmer–Verlet maps.
    /// The middle substep has negative duration.
    Yoshida4,
}

/// Compiled `H(q, p) = T(p) + V(q)` in canonical positions `q` and momenta `p`.
///
/// Pair `q[i]` with `p[i]`: the equations are `dq/dt = ∂T/∂p` and
/// `dp/dt = -∂V/∂q`. Each slice uses the corresponding symbol declaration
/// order. Terms may couple coordinates within their own partition.
#[derive(Debug)]
pub struct SeparableHamiltonian {
    kinetic: HamiltonianTerm,
    potential: HamiltonianTerm,
}

impl SeparableHamiltonian {
    /// Compiles the two terms and their exact gradients once for reuse.
    ///
    /// # Errors
    /// Requires equally sized lists of 1–1,024 distinct symbols. The kinetic
    /// expression may use only momentum symbols and the potential expression
    /// only position symbols. An expression or derivative outside the supported
    /// optimizer subset, including one with symbolic domain conditions, is an error.
    pub fn compile(
        positions: &[Symbol],
        momenta: &[Symbol],
        kinetic: &Expr,
        potential: &Expr,
    ) -> Result<Self, IntegratorError> {
        // Each component program stores a copy of the positional symbol list.
        const MAX_PAIRS: usize = 1024;
        if !(1..=MAX_PAIRS).contains(&positions.len()) || positions.len() != momenta.len() {
            return Err(IntegratorError::HamiltonianDimension {
                positions: positions.len(),
                momenta: momenta.len(),
                maximum: MAX_PAIRS,
            });
        }
        let coordinates: BTreeSet<_> = positions.iter().collect();
        if let Some(shared) = momenta.iter().find(|symbol| coordinates.contains(symbol)) {
            return Err(IntegratorError::SharedCanonicalSymbol(shared.clone()));
        }
        Ok(Self {
            kinetic: HamiltonianTerm::compile(kinetic, momenta)?,
            potential: HamiltonianTerm::compile(potential, positions)?,
        })
    }

    /// Number of canonical pairs (the full phase-space dimension is twice this).
    pub fn dimension(&self) -> usize {
        self.kinetic.gradient.len()
    }

    /// Evaluates `T(p) + V(q)` in binary64, without taking a step.
    ///
    /// # Errors
    /// Returns an error for wrong slice lengths or nonfinite inputs or results.
    pub fn energy(&self, q: &[f64], p: &[f64]) -> Result<f64, IntegratorError> {
        self.validate_phase_point(q, p)?;
        finite(evaluate(&self.kinetic.value, p)? + evaluate(&self.potential.value, q)?)
    }

    /// Returns the next canonical pair `(q, p)` after one signed step.
    ///
    /// # Errors
    /// Returns an error for wrong slice lengths, a zero or nonfinite step, or
    /// nonfinite input or intermediate/output values.
    pub fn step(
        &self,
        method: SymplecticMethod,
        q: &[f64],
        p: &[f64],
        step: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), IntegratorError> {
        self.validate_phase_point(q, p)?;
        validate_step(step)?;
        let (mut q, mut p) = (q.to_vec(), p.to_vec());
        match method {
            SymplecticMethod::StormerVerlet => self.verlet(&mut q, &mut p, step)?,
            SymplecticMethod::Yoshida4 => {
                // w = 1/(2 - cbrt(2)); 2w + (1 - 2w) = 1 and the cubic errors cancel.
                const OUTER: f64 = 1.351_207_191_959_657_8;
                const MIDDLE: f64 = 1.0 - 2.0 * OUTER;
                for weight in [OUTER, MIDDLE, OUTER] {
                    self.verlet(&mut q, &mut p, step * weight)?;
                }
            }
        }
        Ok((q, p))
    }

    fn validate_phase_point(&self, q: &[f64], p: &[f64]) -> Result<(), IntegratorError> {
        validate_state(q, self.dimension(), "position")?;
        validate_state(p, self.dimension(), "momentum")
    }

    fn verlet(&self, q: &mut [f64], p: &mut [f64], step: f64) -> Result<(), IntegratorError> {
        let kick = -0.5 * step;
        self.potential.flow(kick, q, p)?;
        self.kinetic.flow(step, p, q)?;
        self.potential.flow(kick, q, p)
    }
}

#[derive(Debug)]
struct HamiltonianTerm {
    value: OptimizedProgram,
    gradient: Vec<OptimizedProgram>,
}

impl HamiltonianTerm {
    fn compile(expression: &Expr, variables: &[Symbol]) -> Result<Self, IntegratorError> {
        let value = optimize_for_evaluation_with_variables(expression, variables)?;
        let gradient = sparse_gradient(expression, variables)?
            .iter()
            .map(|entry| optimize_for_evaluation_with_variables(entry, variables))
            .collect::<Result<_, _>>()?;
        Ok(Self { value, gradient })
    }

    fn flow(
        &self,
        step: f64,
        arguments: &[f64],
        target: &mut [f64],
    ) -> Result<(), IntegratorError> {
        for (result, partial) in target.iter_mut().zip(&self.gradient) {
            symrs_core::check_cancelled()?;
            *result = finite(step.mul_add(evaluate(partial, arguments)?, *result))?;
        }
        Ok(())
    }
}
