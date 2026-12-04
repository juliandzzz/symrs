//! Cohomology of an explicit finite sector of unintegrated local fields.

use std::collections::BTreeMap;

use symrs_core::{Expr, ExprError};
use thiserror::Error;

use crate::cft::contour::ContourCharge;
use crate::cft::field::{Field, Jet};
use crate::cft::nop::odd;
use crate::cft::ope::OpeAlgebra;

#[derive(Debug, Error)]
pub enum CohomologyError {
    #[error("a BRST current must have odd parity")]
    EvenCurrent,
    #[error("the contour anticommutator does not vanish modulo total derivatives")]
    NotNilpotent,
    #[error("the differential of incoming state {0} lies outside the specified sector")]
    NotClosed(usize),
    #[error(transparent)]
    Scalar(#[from] ExprError),
}

/// Returns closed field representatives forming a basis of
/// `ker(Q|states) / Q(incoming)` over the formal coefficient field.
///
/// Both slices are spanning lists, not necessarily linearly independent.
/// For the full cohomology at one grade, supply the whole state sector and
/// the entire preceding grade that maps into it. No weight, ghost-picture,
/// relative-condition or Fock-space truncation is chosen implicitly.
/// Specialize parameters *before* calling to obtain cohomology at a locus
/// where a generic pivot vanishes. The charge must be nilpotent modulo total
/// derivatives, but the states are **not** taken modulo total derivatives.
pub fn cohomology(
    algebra: &OpeAlgebra,
    charge: &ContourCharge,
    incoming: &[Field],
    states: &[Field],
) -> Result<Vec<Field>, CohomologyError> {
    if charge.current().terms().any(|(word, _)| !odd(word)) {
        return Err(CohomologyError::EvenCurrent);
    }
    if !charge.bracket(algebra, charge).is_zero() {
        return Err(CohomologyError::NotNilpotent);
    }
    let mut domain = Echelon::default();
    for state in states {
        let (independent, _) = domain.reduce(algebra.canonical(state), Field::zero());
        domain.pivot(independent, Field::zero())?;
    }
    let mut quotient = Echelon::default();
    for (index, state) in incoming.iter().enumerate() {
        let boundary = charge.act(algebra, state);
        if !domain.reduce(boundary.clone(), Field::zero()).0.is_zero() {
            return Err(CohomologyError::NotClosed(index));
        }
        let (independent, _) = quotient.reduce(boundary, Field::zero());
        quotient.pivot(independent, Field::zero())?;
    }
    let mut differential = Echelon::default();
    let mut classes = Vec::new();
    for (state, _) in domain.pivots.into_values() {
        let (image, preimage) = differential.reduce(charge.act(algebra, &state), state);
        if image.is_zero() {
            let (class, _) = quotient.reduce(preimage, Field::zero());
            if !class.is_zero() {
                quotient.pivot(class.clone(), Field::zero())?;
                classes.push(class);
            }
        } else {
            differential.pivot(image, preimage)?;
        }
    }
    Ok(classes)
}

// Eliminate directly on the sparse PBW support, carrying a preimage through
// the same row operations. This avoids enumerating a target graded basis.
#[derive(Default)]
struct Echelon {
    pivots: BTreeMap<Vec<Jet>, (Field, Field)>,
}

impl Echelon {
    fn reduce(&self, mut value: Field, mut lift: Field) -> (Field, Field) {
        loop {
            let entry = value
                .terms()
                .next()
                .and_then(|(word, c)| self.pivots.get(word).map(|row| (row, c.clone())));
            let Some(((row, preimage), c)) = entry else {
                return (value, lift);
            };
            value = value.minus(&row.scale(c.clone()));
            lift = lift.minus(&preimage.scale(c));
        }
    }

    fn pivot(&mut self, row: Field, lift: Field) -> Result<(), ExprError> {
        if let Some((word, leading)) = row.terms().next() {
            let inverse = Expr::pow(leading.clone(), -1)?;
            self.pivots.insert(
                word.to_vec(),
                (row.scale(inverse.clone()), lift.scale(inverse)),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
