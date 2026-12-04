//! Exact smooth nonlinear-program optimality equations in primal/dual order.

use std::collections::BTreeSet;

use symrs_core::{Expr, Symbol};
use thiserror::Error;

use super::ad::{
    SparseAdError, SparseMatrix, bounded_free_symbols, sparse_gradient, sparse_hessian,
    sparse_jacobian,
};

mod shooting;
pub use shooting::{MultipleShooting, ShootingStage};

/// Maximum number of decision and multiplier symbols in one KKT system.
pub const MAX_KKT_DIMENSION: usize = 4_096;

/// Validation or symbolic construction failure.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum KktError {
    #[error("{resource} exceeds limit {limit}")]
    ResourceLimit {
        resource: &'static str,
        limit: usize,
    },
    #[error("{quantity} has length {actual}; expected {expected}")]
    Shape {
        quantity: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("duplicate symbol {0:?} in primal, multiplier, or shooting declarations")]
    DuplicateSymbol(Symbol),
    #[error("multiplier {0:?} already occurs in the objective or constraints")]
    MultiplierInProblem(Symbol),
    #[error("{quantity} depends on symbol {symbol:?} outside its stage")]
    NonlocalSymbol {
        quantity: &'static str,
        symbol: Symbol,
    },
    #[error("a shooting state must contain at least one component")]
    EmptyState,
    #[error(transparent)]
    Differentiation(#[from] SparseAdError),
}

/// A minimization problem with equalities `h(x) = 0` and inequalities `g(x) <= 0`.
/// Symbols outside the declared decision variables are fixed parameters.
#[derive(Clone, Debug)]
pub struct NlpProblem {
    variables: Vec<Symbol>,
    objective: Expr,
    equalities: Vec<Expr>,
    inequalities: Vec<Expr>,
}

/// The KKT equations plus the inequality feasibility requirements.
///
/// The residual alone is not a certificate: a solution must also satisfy
/// `inequalities() <= 0` and `inequality_multipliers() >= 0` componentwise.
#[derive(Clone, Debug)]
pub struct KktSystem {
    variables: Vec<Symbol>,
    primal_count: usize,
    equality_count: usize,
    lagrangian: Expr,
    residual: Vec<Expr>,
    inequalities: Vec<Expr>,
}

impl NlpProblem {
    /// Declares decision variables and constraint expressions in caller order.
    ///
    /// # Errors
    /// Returns an error for duplicate decision symbols or an oversized KKT dimension.
    pub fn new(
        variables: Vec<Symbol>,
        objective: Expr,
        equalities: Vec<Expr>,
        inequalities: Vec<Expr>,
    ) -> Result<Self, KktError> {
        check_dimension(variables.len(), equalities.len(), inequalities.len())?;
        declare(&mut BTreeSet::new(), &variables)?;
        Ok(Self {
            variables,
            objective,
            equalities,
            inequalities,
        })
    }

    /// Returns the ordered decision variables.
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    /// Returns the objective to minimize.
    pub fn objective(&self) -> &Expr {
        &self.objective
    }

    /// Returns the equality expressions constrained to zero.
    pub fn equalities(&self) -> &[Expr] {
        &self.equalities
    }

    /// Returns the inequality expressions constrained to be nonpositive.
    pub fn inequalities(&self) -> &[Expr] {
        &self.inequalities
    }

    /// Forms `L = f + λᵀh + μᵀg` and `F = [∇ₓ L, h, μ ⊙ g]` exactly.
    ///
    /// # Errors
    /// Returns an error for a wrong multiplier count, duplicate or captured
    /// multiplier symbols, or a sparse differentiation failure.
    pub fn kkt(
        &self,
        equality_multipliers: &[Symbol],
        inequality_multipliers: &[Symbol],
    ) -> Result<KktSystem, KktError> {
        check_length(
            "equality multipliers",
            self.equalities.len(),
            equality_multipliers.len(),
        )?;
        check_length(
            "inequality multipliers",
            self.inequalities.len(),
            inequality_multipliers.len(),
        )?;
        let mut declared: BTreeSet<_> = self.variables.iter().cloned().collect();
        declare(&mut declared, equality_multipliers)?;
        declare(&mut declared, inequality_multipliers)?;

        let multipliers: Vec<_> = equality_multipliers
            .iter()
            .chain(inequality_multipliers)
            .collect();
        let constraints = self.equalities.iter().chain(&self.inequalities);
        if !multipliers.is_empty() {
            let sources: Vec<_> = std::iter::once(&self.objective)
                .chain(constraints.clone())
                .cloned()
                .collect();
            let symbols = bounded_free_symbols(&sources)?;
            if let Some(&symbol) = multipliers.iter().find(|symbol| symbols.contains(**symbol)) {
                return Err(KktError::MultiplierInProblem(symbol.clone()));
            }
        }
        let weighted_constraints: Vec<_> = multipliers
            .iter()
            .zip(constraints)
            .map(|(dual, constraint)| Expr::mul([Expr::symbol(dual.name()), constraint.clone()]))
            .collect();
        let lagrangian = std::iter::once(&self.objective)
            .chain(&weighted_constraints)
            .sum();
        let residual = sparse_gradient(&lagrangian, &self.variables)?
            .into_iter()
            .chain(self.equalities.iter().cloned())
            .chain(weighted_constraints.into_iter().skip(self.equalities.len()))
            .collect();
        let variables = self
            .variables
            .iter()
            .cloned()
            .chain(multipliers.into_iter().cloned())
            .collect();
        Ok(KktSystem {
            variables,
            primal_count: self.variables.len(),
            equality_count: self.equalities.len(),
            lagrangian,
            residual,
            inequalities: self.inequalities.clone(),
        })
    }
}

impl KktSystem {
    /// Returns unknowns in saddle-point column order `[x, λ, μ]`.
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    /// Returns the exact Lagrangian.
    pub fn lagrangian(&self) -> &Expr {
        &self.lagrangian
    }

    /// Returns rows in order `[stationarity, equality, complementarity]`.
    pub fn residual(&self) -> &[Expr] {
        &self.residual
    }

    /// Returns the separate primal feasibility block `g(x) <= 0`.
    pub fn inequalities(&self) -> &[Expr] {
        &self.inequalities
    }

    /// Returns the multiplier symbols subject to dual feasibility `μ >= 0`.
    pub fn inequality_multipliers(&self) -> &[Symbol] {
        &self.variables[self.primal_count + self.equality_count..]
    }

    /// Differentiates the ordered residual with respect to the ordered unknowns.
    ///
    /// # Errors
    /// Returns a sparse AD error for unsupported expressions or exhausted bounds.
    pub fn jacobian(&self) -> Result<SparseMatrix, SparseAdError> {
        sparse_jacobian(&self.residual, &self.variables)
    }

    /// Differentiates `[h, g]` with respect to the primal variables only.
    ///
    /// # Errors
    /// Returns a sparse AD error for unsupported expressions or exhausted bounds.
    pub fn constraint_jacobian(&self) -> Result<SparseMatrix, SparseAdError> {
        let equalities = &self.residual[self.primal_count..self.primal_count + self.equality_count];
        let constraints: Vec<_> = equalities
            .iter()
            .chain(&self.inequalities)
            .cloned()
            .collect();
        sparse_jacobian(&constraints, &self.variables[..self.primal_count])
    }

    /// Returns the full symmetric Lagrangian Hessian with respect to `x` only.
    ///
    /// # Errors
    /// Returns a sparse AD error for unsupported expressions or exhausted bounds.
    pub fn lagrangian_hessian(&self) -> Result<SparseMatrix, SparseAdError> {
        sparse_hessian(&self.lagrangian, &self.variables[..self.primal_count])
    }
}

fn check_dimension(primal: usize, equalities: usize, inequalities: usize) -> Result<(), KktError> {
    if primal
        .saturating_add(equalities)
        .saturating_add(inequalities)
        > MAX_KKT_DIMENSION
    {
        return Err(KktError::ResourceLimit {
            resource: "KKT dimension",
            limit: MAX_KKT_DIMENSION,
        });
    }
    Ok(())
}

fn check_length(quantity: &'static str, expected: usize, actual: usize) -> Result<(), KktError> {
    if actual != expected {
        return Err(KktError::Shape {
            quantity,
            expected,
            actual,
        });
    }
    Ok(())
}

fn declare(names: &mut BTreeSet<Symbol>, new: &[Symbol]) -> Result<(), KktError> {
    for symbol in new {
        if !names.insert(symbol.clone()) {
            return Err(KktError::DuplicateSymbol(symbol.clone()));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
