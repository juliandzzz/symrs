//! Deterministic simultaneous state updates in a fixed polynomial ring.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::Zero;
use symrs::{Polynomial, Symbol};
use thiserror::Error;

use crate::polynomial::Work;
pub use crate::polynomial::{ExpansionError, PolynomialLimits, PolynomialResource};

/// A polynomial endomorphism. Omitted coordinates are unchanged parameters.
#[derive(Clone, Debug)]
pub struct Transition {
    variables: Vec<Symbol>,
    assignments: BTreeMap<Symbol, Polynomial>,
}

#[derive(Debug, Error)]
pub enum TransitionError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("duplicate ring coordinate {0:?}")]
    DuplicateVariable(Symbol),
    #[error("duplicate assignment to {0:?}")]
    DuplicateAssignment(Symbol),
    #[error("undeclared ring coordinate {0:?}")]
    UndeclaredVariable(Symbol),
    #[error(transparent)]
    Expansion(#[from] ExpansionError),
}

impl Transition {
    pub fn new(
        variables: impl IntoIterator<Item = Symbol>,
        assignments: impl IntoIterator<Item = (Symbol, Polynomial)>,
    ) -> Result<Self, TransitionError> {
        symrs_core::check_cancelled()?;
        let mut variables: Vec<_> = variables.into_iter().collect();
        variables.sort_unstable();
        if let Some(pair) = variables.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(TransitionError::DuplicateVariable(pair[0].clone()));
        }
        let mut transition = Self {
            variables,
            assignments: BTreeMap::new(),
        };
        for (name, value) in assignments {
            symrs_core::check_cancelled()?;
            transition.validate_ring(std::slice::from_ref(&name))?;
            transition.validate_ring(value.variables())?;
            if transition.assignments.insert(name.clone(), value).is_some() {
                return Err(TransitionError::DuplicateAssignment(name));
            }
        }
        Ok(transition)
    }

    /// Enumerates the declared coordinates in canonical symbol order.
    pub fn coordinates(&self) -> impl ExactSizeIterator<Item = &Symbol> {
        self.variables.iter()
    }

    pub fn dimension(&self) -> usize {
        self.variables.len()
    }

    /// Computes `p ∘ F` with simultaneous (not cascading) substitution.
    pub fn pullback(
        &self,
        polynomial: &Polynomial,
        limits: PolynomialLimits,
    ) -> Result<Polynomial, TransitionError> {
        symrs_core::check_cancelled()?;
        self.compose(polynomial, &mut Work::new(limits))
    }

    pub(crate) fn compose(
        &self,
        polynomial: &Polynomial,
        work: &mut Work,
    ) -> Result<Polynomial, TransitionError> {
        self.validate_ring(polynomial.variables())?;
        Ok(work.compose(polynomial, &self.assignments)?)
    }

    pub(crate) fn is_affine(&self, work: &mut Work) -> Result<bool, ExpansionError> {
        for update in self.assignments.values() {
            work.validate(update)?;
            if update.terms().any(|(powers, _)| {
                powers
                    .iter()
                    .copied()
                    .filter(|&e| e != 0)
                    .try_fold(1u32, u32::checked_sub)
                    .is_none()
            }) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(crate) fn has_integral_updates(&self) -> bool {
        self.assignments.values().all(|update| {
            update
                .terms()
                .all(|(_, coefficient)| coefficient.is_integer())
        })
    }

    /// Coefficients in constant-first canonical coordinate order.
    pub(crate) fn affine_coefficients(&self, polynomial: &Polynomial) -> Option<Vec<BigRational>> {
        let mut coefficients = vec![BigRational::zero(); self.dimension() + 1];
        for (powers, value) in polynomial.terms() {
            let mut positions = powers.iter().enumerate().filter(|&(_, &power)| power != 0);
            let column = match positions.next() {
                None => 0,
                Some((index, &1)) if positions.next().is_none() => {
                    self.variables
                        .binary_search(&polynomial.variables()[index])
                        .ok()?
                        + 1
                }
                _ => return None,
            };
            coefficients[column] = value.clone();
        }
        Some(coefficients)
    }

    pub(crate) fn validate_ring(&self, variables: &[Symbol]) -> Result<(), TransitionError> {
        if let Some(outside) = variables
            .iter()
            .find(|var| self.variables.binary_search(var).is_err())
        {
            return Err(TransitionError::UndeclaredVariable(outside.clone()));
        }
        Ok(())
    }
}
