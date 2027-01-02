//! Symbolic compatibility and conservation identities for integrable evolution equations.

use symrs::math::DifferentiationError;
use symrs_core::{Expr, ExprError, Symbol, expand, free_symbols};
use thiserror::Error;

use crate::symbolic::diff;

mod lax;
mod magri;
pub mod painleve;
pub mod solitons;
pub mod zero_curvature;

pub use lax::{
    BoussinesqLaxPair, DifferentialOperator, KdvLaxPair, boussinesq_lax_pair, kdv_lax_pair,
    kdv_residual, miura_defect, miura_transform, mkdv_residual,
};
pub use magri::{KdvCurrent, MagriError, kdv_hierarchy};

/// A family of independent spatial jet symbols `prefix[0]`, `prefix[1]`, … .
///
/// Use distinct prefixes for independent fields and keep parameter names out of
/// these families. Other symbols are constants under the autonomous derivations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvolutionJet {
    prefix: String,
}

/// Errors while forming a symbolic differential identity.
#[derive(Debug, Error)]
pub enum IntegrableError {
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Normalization(#[from] crate::NormalizationError),
    #[error("jet order exceeds usize capacity")]
    JetOrderOverflow,
    #[error("independent fields require distinct jet prefixes")]
    CoincidentJetFamilies,
}

impl EvolutionJet {
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    pub fn at(&self, order: usize) -> Expr {
        Expr::symbol(self.symbol(order).name())
    }

    /// Total spatial derivative of an autonomous expression in this jet family.
    pub fn dx(&self, expression: &Expr) -> Result<Expr, IntegrableError> {
        let mut terms = Vec::new();
        for (order, variable) in self.variables(expression) {
            let next = order
                .checked_add(1)
                .ok_or(IntegrableError::JetOrderOverflow)?;
            terms.push(diff(expression, &variable)? * self.at(next));
        }
        Ok(expand(&Expr::add(terms).with_conditions(
            expression.domain_conditions().iter().cloned(),
        ))?)
    }

    /// Evolutionary time derivative under `∂ₜ u = rhs`, with no explicit `t` dependence.
    pub fn dt(&self, expression: &Expr, rhs: &Expr) -> Result<Expr, IntegrableError> {
        self.dt_with(expression, rhs, |e| self.dx(e))
    }

    /// Evolutionary time derivative for this field, prolonging `rhs` with the
    /// supplied total spatial derivative over all participating fields.
    pub fn dt_with(
        &self,
        expression: &Expr,
        rhs: &Expr,
        dx: impl Fn(&Expr) -> Result<Expr, IntegrableError>,
    ) -> Result<Expr, IntegrableError> {
        let mut terms = Vec::new();
        let mut derivative = rhs.clone();
        let mut previous_order = 0;
        for (order, variable) in self.variables(expression) {
            for _ in previous_order..order {
                derivative = dx(&derivative)?;
            }
            terms.push(diff(expression, &variable)? * &derivative);
            previous_order = order;
        }
        Ok(expand(&Expr::add(terms).with_conditions(
            expression.domain_conditions().iter().cloned(),
        ))?)
    }

    fn variables(&self, expression: &Expr) -> Vec<(usize, Symbol)> {
        let mut variables: Vec<_> = free_symbols(expression)
            .into_iter()
            .filter_map(|symbol| {
                let text = symbol
                    .name()
                    .strip_prefix(&self.prefix)?
                    .strip_prefix('[')?
                    .strip_suffix(']')?;
                let order: usize = text.parse().ok()?;
                (symbol == self.symbol(order)).then_some((order, symbol))
            })
            .collect();
        variables.sort_unstable_by_key(|(order, _)| *order);
        variables
    }

    fn symbol(&self, order: usize) -> Symbol {
        Symbol::new(format!("{}[{order}]", self.prefix))
    }
}
