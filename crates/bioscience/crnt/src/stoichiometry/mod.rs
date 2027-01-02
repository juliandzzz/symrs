//! Exact linear coordinates on a network's stoichiometric subspace.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::math::SymbolicMatrixLimits;
use symrs::{Expr, Symbol, SymbolicExprMatrix};

use super::error::CrntError;

/// A rational linear form that is constant on every stoichiometric class.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConservationLaw(BTreeMap<Symbol, BigRational>);

pub(super) struct StoichiometricSpace {
    pivots: Vec<usize>,
    basis: SymbolicExprMatrix,
}

impl ConservationLaw {
    /// The nonzero weights of the conserved linear form, in species order.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&Symbol, &BigRational)> {
        self.0.iter()
    }

    pub fn linear_form(&self) -> Expr {
        Expr::add(self.0.iter().map(|(coordinate, coefficient)| {
            Expr::mul([
                Expr::from_normalized_rational(coefficient.clone()),
                Expr::symbol(coordinate.name()),
            ])
        }))
    }
}

impl StoichiometricSpace {
    pub(super) fn new(
        transpose: SymbolicExprMatrix,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, CrntError> {
        let rref = transpose.rref_with_limits(limits)?;
        Ok(Self {
            pivots: rref.pivot_columns().to_vec(),
            basis: rref.into_matrix(),
        })
    }

    pub(super) fn dimension(&self) -> usize {
        self.pivots.len()
    }

    pub(crate) fn pivot_indices(&self) -> &[usize] {
        &self.pivots
    }

    pub(crate) fn tangent_basis(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<SymbolicExprMatrix, CrntError> {
        let transposed = self
            .basis
            .iter_stored()
            .map(|(row, column, value)| (column, row, value.clone()));
        Ok(SymbolicExprMatrix::from_triplets_with_limits(
            self.basis.columns(),
            self.dimension(),
            transposed,
            limits,
        )?)
    }

    pub(super) fn conservation_laws<'a>(
        &self,
        species: impl Iterator<Item = &'a Symbol>,
    ) -> Vec<ConservationLaw> {
        let species: Vec<_> = species.collect();
        species
            .iter()
            .enumerate()
            .filter(|(index, _)| self.pivots.binary_search(index).is_err())
            .map(|(free, coordinate)| {
                let mut weights = BTreeMap::from([((*coordinate).clone(), BigRational::one())]);
                for (row, &pivot) in self.pivots.iter().enumerate() {
                    if let Some(entry) = self.basis.get(row, free) {
                        let weight = -entry
                            .as_rational()
                            .expect("RREF of a rational matrix is rational");
                        if !weight.is_zero() {
                            weights.insert(species[pivot].clone(), weight);
                        }
                    }
                }
                ConservationLaw(weights)
            })
            .collect()
    }

    // Pivot coordinates project the row basis of N^T to the identity, so the
    // restricted map has matrix P J B (the columns of B are the basis rows).
    pub(super) fn restrict(
        &self,
        jacobian: &SymbolicExprMatrix,
        limits: SymbolicMatrixLimits,
    ) -> Result<SymbolicExprMatrix, CrntError> {
        let rank = self.dimension();
        let species = self.basis.columns();
        let basis = self.tangent_basis(limits)?;
        let projected = jacobian.iter_stored().filter_map(|(row, column, entry)| {
            let coordinate = self.pivots.binary_search(&row).ok()?;
            Some((coordinate, column, entry.clone()))
        });
        let projected =
            SymbolicExprMatrix::from_triplets_with_limits(rank, species, projected, limits)?;
        Ok(projected.mul_with_limits(&basis, limits)?)
    }
}
