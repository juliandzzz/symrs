//! Finitely presented modules in invariant-factor coordinates.

use symrs_algebra::linear::normal_forms::{DenseMatrix, NormalFormLimits};

use crate::matrix::matrix;
use crate::{Result, TopologyError};

use super::ring::{ChainRing, checked_normalize, join, rank};

/// A direct sum of cyclic torsion factors and a free module, in that order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Module<R: ChainRing> {
    ring: R,
    torsion: Vec<R::Scalar>,
    free_rank: usize,
}

impl<R: ChainRing> Module<R> {
    /// Classifies the cokernel of a presentation whose columns are relations.
    pub fn from_presentation(ring: R, presentation: &DenseMatrix<R::Scalar>) -> Result<Self> {
        let presentation = checked_normalize(ring, presentation)?;
        let (diagonal, _, _) = ring.smith(&presentation)?;
        Ok(Self::from_diagonal(ring, &diagonal).0)
    }

    pub fn invariant_factors(&self) -> &[R::Scalar] {
        &self.torsion
    }

    pub fn free_rank(&self) -> usize {
        self.free_rank
    }

    pub fn generators(&self) -> usize {
        self.torsion.len() + self.free_rank
    }

    pub(super) fn from_diagonal(ring: R, diagonal: &DenseMatrix<R::Scalar>) -> (Self, usize) {
        let rank = rank(diagonal, &ring.zero());
        let units = (0..rank)
            .take_while(|&i| diagonal[(i, i)] == ring.one())
            .count();
        let torsion = (units..rank).map(|i| diagonal[(i, i)].clone()).collect();
        (
            Self {
                ring,
                torsion,
                free_rank: diagonal.rows() - rank,
            },
            units,
        )
    }

    fn reduce(&self, coordinates: &DenseMatrix<R::Scalar>) -> Result<DenseMatrix<R::Scalar>> {
        debug_assert_eq!(coordinates.rows(), self.generators());
        matrix(coordinates.rows(), coordinates.cols(), |row, col| {
            let value = &coordinates[(row, col)];
            self.torsion.get(row).map_or_else(
                || self.ring.normalize(value),
                |modulus| self.ring.remainder(value, modulus),
            )
        })
    }

    fn relations(&self) -> Result<DenseMatrix<R::Scalar>> {
        matrix(self.generators(), self.torsion.len(), |r, c| {
            if r == c {
                self.torsion[c].clone()
            } else {
                self.ring.zero()
            }
        })
    }
}

/// A linear map in invariant-factor coordinates; target torsion rows are reduced.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModuleMap<R: ChainRing> {
    source: Module<R>,
    target: Module<R>,
    matrix: DenseMatrix<R::Scalar>,
}

impl<R: ChainRing> ModuleMap<R> {
    pub fn source(&self) -> &Module<R> {
        &self.source
    }

    pub fn target(&self) -> &Module<R> {
        &self.target
    }

    pub fn matrix(&self) -> &DenseMatrix<R::Scalar> {
        &self.matrix
    }

    /// Tests im(self) = ker(next), including torsion rather than just ranks.
    pub fn is_exact_at(&self, next: &Self) -> Result<bool> {
        if self.target.ring != next.source.ring {
            return Err(TopologyError::IncompatibleCoefficients);
        }
        if self.target != next.source {
            return Err(TopologyError::IncompatibleDimensions);
        }
        let ring = self.target.ring;
        let composite = next
            .target
            .reduce(&ring.product(&next.matrix, &self.matrix)?)?;
        let zero = ring.zero();
        if composite.as_slice().iter().any(|entry| *entry != zero) {
            return Ok(false);
        }
        // Preimage of the next target's relation lattice, projected to the middle generators.
        let lifted = join(&next.matrix, &next.target.relations()?)?;
        let (diagonal, _, right) = ring.smith(&lifted)?;
        let pivot_count = rank(&diagonal, &zero);
        let kernel = matrix(
            self.target.generators(),
            right.cols() - pivot_count,
            |r, c| right[(r, pivot_count + c)].clone(),
        )?;
        let image = join(&self.matrix, &self.target.relations()?)?;
        let (diagonal, left, _) = ring.smith(&image)?;
        let pivot_count = rank(&diagonal, &zero);
        let coordinates = ring.product(&left, &kernel)?;
        Ok((0..coordinates.rows()).all(|r| {
            (0..coordinates.cols()).all(|c| {
                let value = &coordinates[(r, c)];
                if r < pivot_count {
                    ring.remainder(value, &diagonal[(r, r)]) == zero
                } else {
                    *value == zero
                }
            })
        }))
    }

    pub(super) fn from_induced(
        source: &Module<R>,
        target: &Module<R>,
        coordinates: &DenseMatrix<R::Scalar>,
    ) -> Result<Self> {
        Ok(Self {
            source: source.clone(),
            target: target.clone(),
            matrix: target.reduce(coordinates)?,
        })
    }
}

/// Ext^n over Z or Q[x] (including Hom at degree zero).
pub fn ext<R: Pid>(degree: usize, left: &Module<R>, right: &Module<R>) -> Result<Module<R>> {
    derived(degree, left, right, Derived::Ext)
}

/// Tor_n over Z or Q[x] (including the tensor product at degree zero).
pub fn tor<R: Pid>(degree: usize, left: &Module<R>, right: &Module<R>) -> Result<Module<R>> {
    derived(degree, left, right, Derived::Tor)
}

/// Coefficient rings supported by the PID derived-functor computations.
pub trait Pid: ChainRing + sealed::Pid {}

mod sealed {
    pub trait Pid {}
    impl Pid for super::super::IntegerRing {}
    impl Pid for super::super::PolynomialRing {}
}

impl Pid for super::IntegerRing {}
impl Pid for super::PolynomialRing {}

enum Derived {
    Ext,
    Tor,
}

fn derived<R: Pid>(
    degree: usize,
    left: &Module<R>,
    right: &Module<R>,
    kind: Derived,
) -> Result<Module<R>> {
    let dimension = |a: usize, b: usize| a.checked_mul(b).ok_or(TopologyError::SizeOverflow);
    let free_rank = if degree == 0 {
        dimension(left.free_rank, right.free_rank)?
    } else {
        0
    };
    let left_repeats = match (&kind, degree) {
        (Derived::Ext, 1) | (Derived::Tor, 0) => right.free_rank,
        _ => 0,
    };
    let right_repeats = if degree == 0 { left.free_rank } else { 0 };
    let left_count = dimension(left_repeats, left.torsion.len())?;
    let right_count = dimension(right_repeats, right.torsion.len())?;
    let pair_count = if degree <= 1 {
        dimension(left.torsion.len(), right.torsion.len())?
    } else {
        0
    };
    let singles = left_count
        .checked_add(right_count)
        .ok_or(TopologyError::SizeOverflow)?;
    let count = singles
        .checked_add(pair_count)
        .ok_or(TopologyError::SizeOverflow)?;
    let cols = count
        .checked_add(pair_count)
        .ok_or(TopologyError::SizeOverflow)?;
    NormalFormLimits::default().check_shape(cols, cols)?;
    let ring = left.ring;
    // For cyclic inputs, the only nonfree summands are R/(a) and R/(a,b).
    let relations = matrix(count, cols, |r, c| {
        if c == r {
            if r < left_count {
                left.torsion[r % left.torsion.len()].clone()
            } else if r < singles {
                right.torsion[(r - left_count) % right.torsion.len()].clone()
            } else {
                left.torsion[(r - singles) / right.torsion.len()].clone()
            }
        } else if c >= count && r == singles + (c - count) {
            right.torsion[(r - singles) % right.torsion.len()].clone()
        } else {
            ring.zero()
        }
    })?;
    let (diagonal, _, _) = ring.smith(&relations)?;
    let (mut result, _) = Module::from_diagonal(ring, &diagonal);
    result.free_rank = free_rank;
    Ok(result)
}
