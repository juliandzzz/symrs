//! Hyperedge tensor algebra and normal-ordered fermionic products.
//!
//! Index labels are positions in [`Network::axes`]. A single label can occur
//! in any number of slots, including more than once in one factor. Keep the
//! first `output_rank` labels fixed; sum all remaining labels exactly once.
//! [`wick`] projects the operator contractions, [`simplify`] collects
//! signed graph orbits, and [`Network::plan`] schedules dense contractions.

mod canonical;
mod dense;
mod plan;
mod projection;
mod space;
mod wick;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, btree_map::Entry};

use num_rational::BigRational;
use num_traits::Zero;
use symrs_tensor::{Sign, SignedPermutation, TensorError};
use thiserror::Error;

use super::Orbital;
pub use plan::{Plan, Planning};
pub use space::{Axis, Basis, Sector, Space};
pub use symrs_quantum::manybody::second_quant::{LadderKind, Vacuum};
pub use wick::{Contractions, NormalBlock, wick};

/// A commuting product of coefficient tensors, optionally multiplying one
/// residual normal operator. Missing slots on a free axis imply broadcasting.
#[derive(Clone, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub struct Network {
    pub output_rank: usize,
    pub axes: Vec<Axis>,
    pub factors: Vec<Factor>,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Factor {
    pub kind: Kind,
    pub axes: Vec<usize>,
}

/// Both projected kernels carry an explicit sector support (the intermediate
/// index in δ(p,r)δ(r,q)). Overlap slots are ordered as bra, ket.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Kind {
    Tensor {
        name: String,
        generators: Vec<SignedPermutation>,
    },
    Delta(Space),
    Overlap(Space),
    /// One-vector retaining a dummy trace, e.g. ∑ᵢ δ(i,i) = dim(I).
    Ones,
    /// Physical creators followed by annihilators in **word order**, inside colons.
    Normal {
        vacuum: Vacuum,
        creators: usize,
    },
    /// Closed-shell spin sum. Slots are creators, then the matching annihilators
    /// in column order (the reverse of their physical word order).
    SpinFree(Vacuum),
}

/// Sparse exact coefficients; a missing network has coefficient zero.
pub type Expansion = BTreeMap<Network, BigRational>;

#[derive(Debug, Error, Eq, PartialEq)]
pub enum NetworkError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Tensor(#[from] TensorError),
    #[error("axis {0} is outside the network")]
    UnknownAxis(usize),
    #[error("axis {0} has empty support")]
    EmptySpace(usize),
    #[error(
        "invalid basis dependency at axis {0}: cyclic, global with parents, or output depending on a dummy"
    )]
    Dependency(usize),
    #[error("invalid rank for factor {0}")]
    Rank(usize),
    #[error("a Kronecker delta requires matching orthonormal bases")]
    IncompatibleDelta,
    #[error("a fermion cannot carry auxiliary axis {0}")]
    AuxiliaryOperator(usize),
    #[error("a spin-free block must have as many creators as annihilators")]
    UnbalancedSpin,
    #[error("expected commuting scalar factors, not another residual operator")]
    OperatorProduct,
    #[error("expected one positive dimension per axis and an occurrence of each summed axis")]
    Shape,
}

/// Intersect projected equalities, quotient by signed slot permutations and
/// dummy renaming, and immediately cancel zero coefficients.
///
/// # Errors
/// Returns an error on inconsistent network metadata or cancellation.
pub fn simplify(
    terms: impl IntoIterator<Item = (Network, BigRational)>,
) -> Result<Expansion, NetworkError> {
    let mut result = Expansion::new();
    for (term, coefficient) in terms {
        term.validate()?;
        if coefficient.denom().is_zero() {
            return Err(TensorError::ZeroDenominator.into());
        }
        if !coefficient.is_zero() {
            collect(term, coefficient, &mut result)?;
        }
    }
    Ok(result)
}

fn collect(
    term: Network,
    mut coefficient: BigRational,
    result: &mut Expansion,
) -> Result<(), NetworkError> {
    let Some(projected) = projection::reduce(term)? else {
        return Ok(());
    };
    let Some((network, sign)) = canonical::representative(projected)? else {
        return Ok(());
    };
    if sign == Sign::Negative {
        coefficient = -coefficient;
    }
    match result.entry(network) {
        Entry::Vacant(e) => {
            e.insert(coefficient);
        }
        Entry::Occupied(mut e) => {
            *e.get_mut() += coefficient;
            if e.get().is_zero() {
                e.remove();
            }
        }
    }
    Ok(())
}

impl Network {
    fn validate(&self) -> Result<(), NetworkError> {
        symrs_core::check_cancelled()?;
        if self.output_rank > self.axes.len() {
            return Err(NetworkError::UnknownAxis(self.output_rank - 1));
        }
        self.validate_bases()?;
        let mut operator = false;
        for (i, factor) in self.factors.iter().enumerate() {
            let rank = factor.axes.len();
            let valid = match &factor.kind {
                Kind::Delta(_) | Kind::Overlap(_) => rank == 2,
                Kind::Ones => rank == 1,
                Kind::Normal { creators, .. } => *creators <= rank,
                Kind::SpinFree(_) => rank.is_multiple_of(2),
                Kind::Tensor { generators, .. } => {
                    generators.iter().all(|g| g.images().len() == rank)
                }
            };
            if !valid {
                return Err(NetworkError::Rank(i));
            }
            if factor.is_operator() && std::mem::replace(&mut operator, true) {
                return Err(NetworkError::OperatorProduct);
            }
            for &axis in &factor.axes {
                if factor.is_operator() {
                    self.validate_orbital(axis)?;
                } else if axis >= self.axes.len() {
                    return Err(NetworkError::UnknownAxis(axis));
                }
            }
        }
        Ok(())
    }

    fn validate_bases(&self) -> Result<(), NetworkError> {
        let mut children = vec![Vec::new(); self.axes.len()];
        let mut remaining = Vec::new();
        let mut ready = Vec::new();
        for (id, axis) in self.axes.iter().enumerate() {
            if axis.space.0.is_empty() {
                return Err(NetworkError::EmptySpace(id));
            }
            remaining.push(axis.parents.len());
            if axis.parents.is_empty() {
                ready.push(id);
            }
            for &parent in &axis.parents {
                if parent >= self.axes.len() {
                    return Err(NetworkError::UnknownAxis(parent));
                }
                if axis.basis == Basis::Molecular
                    || (id < self.output_rank && parent >= self.output_rank)
                {
                    return Err(NetworkError::Dependency(id));
                }
                children[parent].push(id);
            }
        }
        while let Some(parent) = ready.pop() {
            symrs_core::check_cancelled()?;
            for &child in &children[parent] {
                remaining[child] -= 1;
                if remaining[child] == 0 {
                    ready.push(child);
                }
            }
        }
        if let Some(id) = remaining.iter().position(|&n| n != 0) {
            return Err(NetworkError::Dependency(id));
        }
        Ok(())
    }

    fn validate_orbital(&self, id: usize) -> Result<(), NetworkError> {
        let axis = self.axes.get(id).ok_or(NetworkError::UnknownAxis(id))?;
        if axis.space.0.iter().any(|sector| sector.orbital().is_none()) {
            return Err(NetworkError::AuxiliaryOperator(id));
        }
        Ok(())
    }
}

impl Factor {
    /// An ordinary tensor with no assumed slot symmetries.
    #[must_use]
    pub fn tensor(name: impl Into<String>, axes: impl Into<Vec<usize>>) -> Self {
        Self {
            kind: Kind::Tensor {
                name: name.into(),
                generators: Vec::new(),
            },
            axes: axes.into(),
        }
    }

    fn is_operator(&self) -> bool {
        matches!(self.kind, Kind::Normal { .. } | Kind::SpinFree(_))
    }
}
