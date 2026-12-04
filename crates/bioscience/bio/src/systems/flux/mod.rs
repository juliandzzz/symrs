//! Exact rational stoichiometric kernels and support-minimal fluxes.

use num_rational::BigRational;
use num_traits::Signed;
use symrs::{SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits};
use symrs_crnt::{CrntError, network::ReactionNetwork};
use thiserror::Error;

/// Allowed sign of a reaction flux, in the orientation of its matrix column.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReactionDirection {
    ForwardOnly,
    Reversible,
}

/// A nonzero, support-minimal feasible flux, represented sparsely.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FluxMode(Vec<(usize, BigRational)>);

impl FluxMode {
    /// Nonzero `(reaction_index, flux)` pairs in reaction order. The first
    /// nonzero entry has absolute value one; flux signs are not quotiented out.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (usize, &BigRational)> {
        self.0.iter().map(|(index, flux)| (*index, flux))
    }
}

/// A species-by-reaction matrix with unguarded rational entries.
#[derive(Clone, Debug)]
pub struct Stoichiometry {
    matrix: SymbolicExprMatrix,
    limits: SymbolicMatrixLimits,
}

#[derive(Debug, Error)]
pub enum StoichiometryError {
    #[error("stoichiometry requires unguarded rational matrix entries")]
    NonRationalMatrix,
    #[error("expected {expected} reaction directions, received {actual}")]
    DirectionCount { expected: usize, actual: usize },
    #[error("elementary flux search exhausted its budget of {limit} support tests")]
    SupportLimit { limit: usize },
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Network(#[from] CrntError),
}

impl Stoichiometry {
    /// Uses the supplied unguarded rational matrix, in species-by-reaction order.
    pub fn from_matrix(
        matrix: SymbolicExprMatrix,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, StoichiometryError> {
        if !matrix.domain_conditions().is_empty()
            || matrix
                .iter_stored()
                .any(|(_, _, entry)| entry.as_rational().is_none())
        {
            return Err(StoichiometryError::NonRationalMatrix);
        }
        Ok(Self { matrix, limits })
    }

    /// Uses the CRNT product-minus-reactant matrix, preserving species and
    /// reaction order. A CRNT reversible pair consists of two directed columns.
    /// Opposing directed columns may therefore form a two-reaction mode.
    /// For modes in net reversible coordinates, instead supply one signed
    /// column per reversible reaction via [`Self::from_matrix`].
    pub fn from_network(
        network: &ReactionNetwork,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, StoichiometryError> {
        Ok(Self {
            matrix: network.stoichiometric_matrix(limits)?,
            limits,
        })
    }

    /// Column basis of `ker N`, with coordinates in reaction order.
    pub fn flux_kernel(&self) -> Result<Vec<SymbolicExprMatrix>, StoichiometryError> {
        Ok(self.matrix.nullspace_with_limits(self.limits)?)
    }

    /// Column basis of `ker Nᵀ`, with coordinates in species order.
    pub fn conservation_kernel(&self) -> Result<Vec<SymbolicExprMatrix>, StoichiometryError> {
        Ok(self
            .matrix
            .transpose_with_limits(self.limits)?
            .nullspace_with_limits(self.limits)?)
    }

    /// Enumerates all feasible support-minimal flux modes of `Nv=0`.
    ///
    /// A feasible full-support vector on a support of nullity greater than one
    /// can be perturbed in its kernel until it loses a coordinate without
    /// changing signs. Thus modes are precisely full-support vectors on
    /// one-dimensional restricted kernels satisfying the irreversible signs.
    /// Both orientations are returned for fully reversible modes.
    ///
    /// Supports of size at most `rank(N)+1` are visited in increasing size and
    /// lexicographic order. The search is exponential in general; exhaustion
    /// returns an error, never a partial list.
    pub fn elementary_flux_modes(
        &self,
        directions: &[ReactionDirection],
        max_support_tests: usize,
    ) -> Result<Vec<FluxMode>, StoichiometryError> {
        let reaction_count = self.matrix.columns();
        if directions.len() != reaction_count {
            return Err(StoichiometryError::DirectionCount {
                expected: reaction_count,
                actual: directions.len(),
            });
        }
        let rank = self.matrix.rank_with_limits(self.limits)?;
        let mut columns = vec![Vec::new(); reaction_count];
        for (row, column, entry) in self.matrix.iter_stored() {
            columns[column].push((row, entry));
        }
        let mut remaining = max_support_tests;
        let mut modes = Vec::new();
        for size in 1..=reaction_count.min(rank.saturating_add(1)) {
            let mut support = (0..size).collect::<Vec<_>>();
            loop {
                remaining = remaining
                    .checked_sub(1)
                    .ok_or(StoichiometryError::SupportLimit {
                        limit: max_support_tests,
                    })?;
                let triplets = support.iter().enumerate().flat_map(|(local, &original)| {
                    columns[original]
                        .iter()
                        .map(move |&(row, value)| (row, local, value.clone()))
                });
                let submatrix = SymbolicExprMatrix::from_triplets_with_limits(
                    self.matrix.rows(),
                    size,
                    triplets,
                    self.limits,
                )?;
                let basis = submatrix.nullspace_with_limits(self.limits)?;
                if let [ray] = basis.as_slice() {
                    add_feasible_modes(&mut modes, ray, &support, directions);
                }
                if !next_support(&mut support, reaction_count) {
                    break;
                }
            }
        }
        Ok(modes)
    }
}

fn next_support(support: &mut [usize], columns: usize) -> bool {
    let Some(index) = (0..support.len())
        .rev()
        .find(|&index| support[index] < columns - support.len() + index)
    else {
        return false;
    };
    let first = support[index] + 1;
    for (offset, item) in support[index..].iter_mut().enumerate() {
        *item = first + offset;
    }
    true
}

fn add_feasible_modes(
    modes: &mut Vec<FluxMode>,
    ray: &SymbolicExprMatrix,
    support: &[usize],
    directions: &[ReactionDirection],
) {
    if ray.stored_entries() != support.len() {
        return;
    }
    let coordinates = ray
        .iter_stored()
        .map(|(_, _, value)| {
            value
                .as_rational()
                .expect("rational elimination stays rational")
        })
        .collect::<Vec<_>>();
    let scale = coordinates[0].abs();
    for sign in [true, false] {
        let compatible = support.iter().zip(&coordinates).all(|(&index, value)| {
            directions[index] == ReactionDirection::Reversible || value.is_positive() == sign
        });
        if compatible {
            modes.push(FluxMode(
                support
                    .iter()
                    .zip(&coordinates)
                    .map(|(&index, &value)| {
                        (
                            index,
                            if sign {
                                value / &scale
                            } else {
                                -value / &scale
                            },
                        )
                    })
                    .collect(),
            ));
        }
    }
}

#[cfg(test)]
mod tests;
