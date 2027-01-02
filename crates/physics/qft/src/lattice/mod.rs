//! Exact lattice gauge theory on the hypercubic lattice.

use thiserror::Error;

mod combinatorics;
mod constants;
pub mod finite_volume;
pub mod hmc;
pub mod interop;
pub mod irreps;
mod orthogonal;
pub mod perturbation;
mod rational_function;
mod unitary;
pub mod wick;
mod wilson;

pub use orthogonal::{
    orthogonal_haar_moment, orthogonal_weingarten, orthogonal_weingarten_at,
    orthogonal_zonal_spherical,
};
pub use rational_function::DimensionRational;
pub use unitary::{
    BalancedLink, independent_link_moment, unitary_weingarten, unitary_weingarten_at,
};
pub use wilson::{CreutzSeries, WilsonLattice, WilsonSeries};

/// Highest supported generic order: number of unitary entries of each orientation,
/// or half the number of orthogonal entries. A link whose entries and conjugates
/// are all the same matrix element uses the exact beta-integral closed form up to
/// [`MAX_REPEATED_ENTRY_ORDER`].
pub const MAX_WEINGARTEN_ORDER: usize = 6;

/// Highest supported repeated-single-entry order. The symbolic moment stores a
/// degree-`order` denominator polynomial, so this separate ceiling bounds its
/// storage and coefficient sizes.
pub const MAX_REPEATED_ENTRY_ORDER: usize = 32;

/// Zero-based `(row, column)` indices of a fundamental matrix entry.
pub type MatrixEntry = (usize, usize);

/// Invalid input or an expansion outside this module's supported range.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LatticeError {
    #[error("group dimension must be positive")]
    ZeroDimension,
    #[error("group index {index} is out of bounds for dimension {dimension}")]
    IndexOutOfBounds { index: usize, dimension: usize },
    #[error("cycle lengths and partition parts must be positive")]
    ZeroPart,
    #[error("Weingarten order exceeds {MAX_WEINGARTEN_ORDER}")]
    WeingartenOrder,
    #[error("repeated-entry Haar moment order exceeds {MAX_REPEATED_ENTRY_ORDER}")]
    RepeatedEntryOrder,
    #[error("partition size {partition} differs from coset size {coset}")]
    MismatchedPartition { partition: usize, coset: usize },
    #[error(
        "balanced integration requires equal counts, got {entries} entries and {conjugates} conjugates"
    )]
    Unbalanced { entries: usize, conjugates: usize },
    #[error("Wilson action requires SU(N) with N at least two")]
    WilsonColors,
    #[error("a planar Wilson loop needs at least two lattice dimensions")]
    WilsonLatticeDimension,
    #[error("Wilson series relative order {requested} exceeds {limit} in this lattice dimension")]
    WilsonOrder { requested: usize, limit: usize },
    #[error("rectangular area does not fit in usize")]
    AreaOverflow,
    #[error("Creutz ratio requires positive side lengths")]
    CreutzDimensions,
}

fn checked_cycle_type(lengths: &[usize]) -> Result<Vec<usize>, LatticeError> {
    let mut total = 0usize;
    for &length in lengths {
        if length == 0 {
            return Err(LatticeError::ZeroPart);
        }
        total = total
            .checked_add(length)
            .ok_or(LatticeError::WeingartenOrder)?;
        check_order(total)?;
    }
    let mut sorted = lengths.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    Ok(sorted)
}

fn check_order(order: usize) -> Result<(), LatticeError> {
    if order > MAX_WEINGARTEN_ORDER {
        return Err(LatticeError::WeingartenOrder);
    }
    Ok(())
}

fn check_dimension(dimension: usize) -> Result<(), LatticeError> {
    if dimension == 0 {
        return Err(LatticeError::ZeroDimension);
    }
    Ok(())
}

fn check_entries<'a>(
    dimension: usize,
    entries: impl IntoIterator<Item = &'a MatrixEntry>,
) -> Result<(), LatticeError> {
    for &(row, col) in entries {
        let index = row.max(col);
        if index >= dimension {
            return Err(LatticeError::IndexOutOfBounds { index, dimension });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
