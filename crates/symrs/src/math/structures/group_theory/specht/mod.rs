//! Exact standard Young tableaux and Specht modules for symmetric groups.
//!
//! A partition `lambda` of `n` indexes the irreducible representation `S^lambda`
//! of the symmetric group on `n` points. This module enumerates the standard
//! Young tableaux of the partition and builds both classical matrix models on
//! that basis:
//!
//! - Young's orthogonal form, whose adjacent-transposition matrices are
//!   orthogonal with exact entries in a quadratic extension of the rationals
//!   (exposed as [`QuadraticSurd`]);
//! - Young's rational seminormal form, obtained from the orthogonal form by a
//!   positive diagonal change of basis, whose entries are rational.
//!
//! Character values are computed matrix-free from the seminormal form by
//! propagating basis vectors through the sparse adjacent generators. The trace
//! is exact and integral; no symbolic simplification is involved.
//!
//! Tableaux use one-based labels, rows are listed top to bottom, and partition
//! parts are positive and nonincreasing. The empty partition is the trivial
//! representation of the symmetric group on zero points.

use std::collections::HashMap;

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use crate::math::permutation_group::Permutation;

mod surd;
mod tableaux;

pub use surd::QuadraticSurd;
pub use tableaux::{StandardTableau, standard_tableaux, standard_tableaux_with_limits};

use surd::positive_off_diagonal;
use tableaux::adjacent_data;

/// Default maximum symmetric-group degree used by [`SpechtLimits::default`].
pub const DEFAULT_SPECHT_DEGREE: usize = 12;
/// Default maximum Specht dimension used by [`SpechtLimits::default`].
pub const DEFAULT_SPECHT_DIMENSION: usize = 1024;

/// Caller-selected bounds for tableau enumeration and Specht matrices.
///
/// The limits are the only resource bounds: a partition is rejected exactly
/// when its checked degree or its hook-length dimension exceeds them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpechtLimits {
    max_degree: usize,
    max_dimension: usize,
}

impl Default for SpechtLimits {
    fn default() -> Self {
        Self {
            max_degree: DEFAULT_SPECHT_DEGREE,
            max_dimension: DEFAULT_SPECHT_DIMENSION,
        }
    }
}

impl SpechtLimits {
    /// Caps the number of permuted points, that is, the partition degree.
    #[must_use]
    pub const fn with_max_degree(mut self, limit: usize) -> Self {
        self.max_degree = limit;
        self
    }

    /// Caps the number of standard tableaux, equivalently the matrix size.
    #[must_use]
    pub const fn with_max_dimension(mut self, limit: usize) -> Self {
        self.max_dimension = limit;
        self
    }
}

/// Errors from standard-tableau construction and Specht character evaluation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SpechtError {
    /// A partition row has length zero.
    #[error("partition part at row {row} is zero; every part must be positive")]
    ZeroPart { row: usize },
    /// Partition rows are not in nonincreasing order.
    #[error("partition part at row {row} is {part}, greater than the previous part {previous}")]
    NotNonincreasing {
        row: usize,
        previous: usize,
        part: usize,
    },
    /// The partition degree does not fit in `usize`.
    #[error("partition degree overflowed usize")]
    DegreeOverflow,
    /// The partition degree exceeds the configured limit.
    #[error("partition degree {degree} exceeds limit {limit}")]
    DegreeLimit { degree: usize, limit: usize },
    /// The exact Specht dimension exceeds the configured limit.
    #[error("Specht dimension {dimension} exceeds limit {limit}")]
    DimensionLimit { dimension: BigUint, limit: usize },
    /// A permutation acts on a different number of points than the partition.
    #[error("permutation degree {actual} does not match partition degree {expected}")]
    DegreeMismatch { expected: usize, actual: usize },
    /// An adjacent-transposition index does not belong to the partition degree.
    #[error("adjacent transposition index {index} is outside the degree-{degree} range")]
    InvalidGenerator { index: usize, degree: usize },
    /// A cycle type does not sum to the partition degree.
    #[error("cycle type has total length {total}, expected partition degree {expected}")]
    CycleTypeMismatch { expected: usize, total: usize },
    /// A cycle type contains a zero-length cycle.
    #[error("cycle type entry at position {position} is zero")]
    ZeroCycleLength { position: usize },
}

/// A Specht module `S^lambda` with its standard-tableau basis and generators.
#[derive(Clone, Debug)]
pub struct SpechtModule {
    partition: Box<[usize]>,
    tableaux: Box<[StandardTableau]>,
    generators: Box<[Generator]>,
}

#[derive(Clone, Debug)]
struct Generator {
    diagonal: Box<[BigRational]>,
    partner: Box<[Option<usize>]>,
    seminormal_off_diagonal: Box<[BigRational]>,
    orthogonal_off_diagonal: Box<[QuadraticSurd]>,
}

impl SpechtModule {
    /// Constructs the module with the default degree and dimension bounds.
    pub fn new(partition: &[usize]) -> Result<Self, SpechtError> {
        Self::with_limits(partition, SpechtLimits::default())
    }

    /// Constructs the module subject to explicit caller-selected bounds.
    pub fn with_limits(partition: &[usize], limits: SpechtLimits) -> Result<Self, SpechtError> {
        let tableaux = standard_tableaux_with_limits(partition, limits)?;
        let mut index = HashMap::with_capacity(tableaux.len());
        for (position, tableau) in tableaux.iter().enumerate() {
            index.insert(tableau.key(), position);
        }
        let degree = partition.iter().sum::<usize>();
        let generators = (1..degree)
            .map(|adjacent| build_generator(&tableaux, &index, adjacent))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Ok(Self {
            partition: partition.into(),
            tableaux: tableaux.into_boxed_slice(),
            generators,
        })
    }

    /// Returns the partition shape.
    pub fn partition(&self) -> &[usize] {
        &self.partition
    }

    /// Returns the number of standard tableaux, equivalently the matrix size.
    pub fn dimension(&self) -> usize {
        self.tableaux.len()
    }

    /// Returns the standard tableaux in lexicographic order, the matrix basis.
    pub fn tableaux(&self) -> &[StandardTableau] {
        &self.tableaux
    }

    /// Returns the orthogonal matrix of the adjacent transposition `s_adjacent`.
    pub fn orthogonal_generator(
        &self,
        adjacent: usize,
    ) -> Result<Vec<Vec<QuadraticSurd>>, SpechtError> {
        let generator = self.generator(adjacent)?;
        let dimension = self.dimension();
        let mut matrix =
            vec![vec![QuadraticSurd::from_rational(BigRational::zero()); dimension]; dimension];
        for row in 0..dimension {
            matrix[row][row] = QuadraticSurd::from_rational(generator.diagonal[row].clone());
            if let Some(partner) = generator.partner[row]
                && row < partner
            {
                matrix[row][partner] = generator.orthogonal_off_diagonal[row].clone();
                matrix[partner][row] = generator.orthogonal_off_diagonal[row].clone();
            }
        }
        Ok(matrix)
    }

    /// Returns the rational seminormal matrix of the adjacent transposition `s_adjacent`.
    pub fn seminormal_generator(
        &self,
        adjacent: usize,
    ) -> Result<Vec<Vec<BigRational>>, SpechtError> {
        let generator = self.generator(adjacent)?;
        let dimension = self.dimension();
        let mut matrix = vec![vec![BigRational::zero(); dimension]; dimension];
        for row in 0..dimension {
            matrix[row][row] = generator.diagonal[row].clone();
            if let Some(partner) = generator.partner[row] {
                matrix[row][partner] = generator.seminormal_off_diagonal[row].clone();
            }
        }
        Ok(matrix)
    }

    /// Returns the rational seminormal matrix of an arbitrary permutation.
    ///
    /// The permutation is decomposed into adjacent transpositions by bubble
    /// sort; the result is independent of that decomposition because the
    /// seminormal matrices form a representation of the symmetric group.
    pub fn seminormal_matrix(
        &self,
        permutation: &Permutation,
    ) -> Result<Vec<Vec<BigRational>>, SpechtError> {
        self.check_permutation(permutation)?;
        let dimension = self.dimension();
        let mut matrix = vec![vec![BigRational::zero(); dimension]; dimension];
        for (position, row) in matrix.iter_mut().enumerate() {
            row[position] = BigRational::one();
        }
        for adjacent in adjacent_decomposition(permutation) {
            let generator = &self.generators[adjacent - 1];
            let mut next = vec![vec![BigRational::zero(); dimension]; dimension];
            for row in 0..dimension {
                let partner = generator.partner[row];
                for column in 0..dimension {
                    let mut value = &generator.diagonal[row] * &matrix[row][column];
                    if let Some(partner) = partner {
                        value += &generator.seminormal_off_diagonal[row] * &matrix[partner][column];
                    }
                    next[row][column] = value;
                }
            }
            matrix = next;
        }
        Ok(matrix)
    }

    /// Returns the exact irreducible character value `chi^lambda(permutation)`.
    pub fn character(&self, permutation: &Permutation) -> Result<BigInt, SpechtError> {
        let trace = self.character_rational(permutation)?;
        assert!(trace.is_integer(), "Specht character is an integer");
        Ok(trace.to_integer())
    }

    /// Returns the character at the permutation with the supplied cycle type.
    pub fn character_of_cycle_type(&self, cycle_type: &[usize]) -> Result<BigInt, SpechtError> {
        let degree = self.partition.iter().sum::<usize>();
        let mut total = 0usize;
        for (position, &length) in cycle_type.iter().enumerate() {
            if length == 0 {
                return Err(SpechtError::ZeroCycleLength { position });
            }
            total = total
                .checked_add(length)
                .ok_or(SpechtError::DegreeOverflow)?;
        }
        if total != degree {
            return Err(SpechtError::CycleTypeMismatch {
                expected: degree,
                total,
            });
        }
        self.character(&permutation_of_cycle_type(cycle_type, degree))
    }

    fn generator(&self, adjacent: usize) -> Result<&Generator, SpechtError> {
        let degree = self.partition.iter().sum::<usize>();
        if adjacent == 0 || adjacent >= degree {
            return Err(SpechtError::InvalidGenerator {
                index: adjacent,
                degree,
            });
        }
        Ok(&self.generators[adjacent - 1])
    }

    fn check_permutation(&self, permutation: &Permutation) -> Result<(), SpechtError> {
        let expected = self.partition.iter().sum::<usize>();
        if permutation.degree() == expected {
            Ok(())
        } else {
            Err(SpechtError::DegreeMismatch {
                expected,
                actual: permutation.degree(),
            })
        }
    }

    fn character_rational(&self, permutation: &Permutation) -> Result<BigRational, SpechtError> {
        self.check_permutation(permutation)?;
        let decomposition = adjacent_decomposition(permutation);
        let dimension = self.dimension();
        let mut vector = vec![BigRational::zero(); dimension];
        let mut next = vec![BigRational::zero(); dimension];
        let mut trace = BigRational::zero();
        for basis in 0..dimension {
            vector.fill(BigRational::zero());
            vector[basis] = BigRational::one();
            for &adjacent in &decomposition {
                let generator = &self.generators[adjacent - 1];
                apply_generator(generator, &vector, &mut next);
                std::mem::swap(&mut vector, &mut next);
            }
            trace += &vector[basis];
        }
        Ok(trace)
    }
}

/// Returns the exact irreducible character `chi^lambda(permutation)` with default bounds.
pub fn specht_character(
    partition: &[usize],
    permutation: &Permutation,
) -> Result<BigInt, SpechtError> {
    SpechtModule::new(partition)?.character(permutation)
}

/// Returns the exact irreducible character subject to explicit caller-selected bounds.
pub fn specht_character_with_limits(
    partition: &[usize],
    permutation: &Permutation,
    limits: SpechtLimits,
) -> Result<BigInt, SpechtError> {
    SpechtModule::with_limits(partition, limits)?.character(permutation)
}

fn build_generator(
    tableaux: &[StandardTableau],
    index: &HashMap<Vec<usize>, usize>,
    adjacent: usize,
) -> Generator {
    let dimension = tableaux.len();
    let mut distances = Vec::with_capacity(dimension);
    let mut partners = Vec::with_capacity(dimension);
    for tableau in tableaux {
        let (distance, partner) = adjacent_data(tableau, adjacent);
        distances.push(distance);
        partners.push(partner.map(|partner| index[&partner.key()]));
    }
    let mut diagonal = Vec::with_capacity(dimension);
    let mut partner_columns = Vec::with_capacity(dimension);
    let mut seminormal_off = Vec::with_capacity(dimension);
    let mut orthogonal_off = Vec::with_capacity(dimension);
    for (position, (&distance, &partner)) in distances.iter().zip(partners.iter()).enumerate() {
        let reciprocal = BigRational::new(1.into(), distance.into());
        partner_columns.push(partner);
        match partner {
            Some(other) if position < other => {
                let squared = BigRational::one() - &reciprocal * &reciprocal;
                seminormal_off.push(squared);
                orthogonal_off.push(positive_off_diagonal(distance));
            }
            Some(_) => {
                seminormal_off.push(BigRational::one());
                orthogonal_off.push(positive_off_diagonal(distance));
            }
            None => {
                seminormal_off.push(BigRational::zero());
                orthogonal_off.push(QuadraticSurd::from_rational(BigRational::zero()));
            }
        }
        diagonal.push(reciprocal);
    }
    Generator {
        diagonal: diagonal.into_boxed_slice(),
        partner: partner_columns.into_boxed_slice(),
        seminormal_off_diagonal: seminormal_off.into_boxed_slice(),
        orthogonal_off_diagonal: orthogonal_off.into_boxed_slice(),
    }
}

fn apply_generator(generator: &Generator, vector: &[BigRational], next: &mut [BigRational]) {
    for row in 0..vector.len() {
        next[row] = &generator.diagonal[row] * &vector[row];
        if let Some(partner) = generator.partner[row] {
            next[row] += &generator.seminormal_off_diagonal[row] * &vector[partner];
        }
    }
}

fn adjacent_decomposition(permutation: &Permutation) -> Vec<usize> {
    let mut images = permutation.images().to_vec();
    let degree = images.len();
    let mut swaps = Vec::new();
    for _ in 0..degree {
        for position in 0..degree.saturating_sub(1) {
            if images[position] > images[position + 1] {
                images.swap(position, position + 1);
                swaps.push(position + 1);
            }
        }
    }
    debug_assert!(images.iter().copied().eq(0..degree));
    swaps
}

fn permutation_of_cycle_type(cycle_type: &[usize], degree: usize) -> Permutation {
    let mut images = (0..degree).collect::<Vec<_>>();
    let mut start = 0usize;
    for &length in cycle_type {
        for offset in 0..length {
            images[start + offset] = start + (offset + 1) % length;
        }
        start += length;
    }
    Permutation::new(images).expect("validated cycle type is a permutation")
}

#[cfg(test)]
mod tests;
