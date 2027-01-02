//! Constant-coefficient linear conservation laws of the scaled vector field.

use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs::math::SymbolicMatrixLimits;
use symrs::{Expr, Polynomial, RationalFunction, Symbol, SymbolicExprMatrix};

use crate::error::CrntError;

use super::domain::clear_denominators;

/// A law `L_s(x) + ε L_f(z)` conserved by the full scaled ODE for every `ε > 0`.
/// The slow-limit conserved form is `L_s(x)`, not `L_s(x) + L_f(h(x))`.
/// Fixed totals used as chart parameters are not included as state variables.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScaledConservationLaw {
    slow: BTreeMap<Symbol, BigRational>,
    fast: BTreeMap<Symbol, BigRational>,
}

impl ScaledConservationLaw {
    /// Nonzero rational weights in the conserved slow-limit form `L_s`.
    pub fn slow_weights(&self) -> &BTreeMap<Symbol, BigRational> {
        &self.slow
    }

    /// Nonzero weights of `L_f`, which is multiplied by `ε` in the full law.
    pub fn fast_weights(&self) -> &BTreeMap<Symbol, BigRational> {
        &self.fast
    }

    /// The exact form conserved along the reduced slow ODE.
    pub fn slow_limit_form(&self) -> Expr {
        Expr::add(self.slow.iter().map(|(key, coefficient)| {
            Expr::mul([
                Expr::from_normalized_rational(coefficient.clone()),
                Expr::symbol(key.name()),
            ])
        }))
    }
}

pub(super) fn identify(
    slow: &[(Symbol, Expr)],
    fast: &[(Symbol, Expr)],
    slow_rhs: &[RationalFunction],
    fast_rhs: &[RationalFunction],
    limits: SymbolicMatrixLimits,
) -> Result<Vec<ScaledConservationLaw>, CrntError> {
    // The full time derivative is L_s(f) + L_f(g). Take the rational
    // constant-coefficient nullspace over all monomials in states and parameters.
    let rhs: Vec<_> = slow_rhs.iter().chain(fast_rhs).cloned().collect();
    let (_, numerators) = clear_denominators(&rhs)?;
    let kernel = coefficient_matrix(&numerators, limits)?.nullspace_with_limits(limits)?;
    Ok(kernel
        .iter()
        .map(|vector| ScaledConservationLaw {
            slow: weights(vector, 0, slow),
            fast: weights(vector, slow.len(), fast),
        })
        .collect())
}

fn coefficient_matrix(
    polynomials: &[Polynomial],
    limits: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, CrntError> {
    let mut monomials = BTreeMap::new();
    let mut entries = Vec::new();
    for (column, polynomial) in polynomials.iter().enumerate() {
        for (powers, coefficient) in polynomial.terms() {
            let monomial: Vec<_> = polynomial
                .variables()
                .iter()
                .zip(powers)
                .filter(|&(_, &power)| power != 0)
                .collect();
            let next_row = monomials.len();
            let row = *monomials.entry(monomial).or_insert(next_row);
            entries.push((
                row,
                column,
                Expr::from_normalized_rational(coefficient.clone()),
            ));
        }
    }
    Ok(SymbolicExprMatrix::from_triplets_with_limits(
        monomials.len(),
        polynomials.len(),
        entries,
        limits,
    )?)
}

fn weights(
    vector: &SymbolicExprMatrix,
    offset: usize,
    equations: &[(Symbol, Expr)],
) -> BTreeMap<Symbol, BigRational> {
    equations
        .iter()
        .enumerate()
        .filter_map(|(row, (key, _))| {
            let value = vector.get(offset + row, 0)?;
            Some((
                key.clone(),
                value
                    .as_rational()
                    .expect("kernel of rational matrix is rational")
                    .clone(),
            ))
        })
        .collect()
}
