//! Exact rational symmetric functions in five classical bases.
//! Partitions are positive, nonincreasing parts; the empty partition indexes the unit.
//! Operations are in the stable ring (no finite-alphabet truncation).
//!
//! ```
//! use symrs::math::combinatorics::symmetric::{SymmetricBasis, SymmetricFunction};
//!
//! let s2 = SymmetricFunction::basis_element(SymmetricBasis::Schur, &[2])?;
//! let result = s2.plethysm(&s2)?;
//! let indices: Vec<_> = result.terms().map(|(index, _)| index).collect();
//! assert_eq!(indices, [&[2, 2][..], &[4][..]]);
//! # Ok::<(), symrs::math::combinatorics::symmetric::SymmetricError>(())
//! ```

mod basis;
pub mod macdonald;
pub mod qsym;
mod tableaux;

use std::borrow::Cow;
use std::collections::BTreeMap;

use basis::{Expansion, add_term, centralizer_order, conjugate, multiply_indices, shapes, weight};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use tableaux::{contains, lattice_count};
use thiserror::Error;

pub use basis::SymmetricBasis;

/// Maximum degree for partition enumeration, determinants, and tableau counts.
pub const MAX_SYMMETRIC_DEGREE: usize = 12;

// The bounded tableau and rim-hook counts have at most n! paths; 20! fits i64.
const _: () = assert!(MAX_SYMMETRIC_DEGREE <= 20);

/// Failure at the input boundary of a bounded exact symmetric-function operation.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum SymmetricError {
    /// The index is not a sequence of positive, nonincreasing parts.
    #[error("a partition must have positive parts in nonincreasing order")]
    InvalidPartition,
    /// An input or output degree is greater than the supported bound.
    #[error("symmetric-function degree {requested} exceeds {MAX_SYMMETRIC_DEGREE}")]
    DegreeLimitExceeded { requested: usize },
    /// A sparse input coefficient was made with an invalid raw denominator.
    #[error("coefficient at term {index} has zero denominator")]
    ZeroDenominator { index: usize },
    /// Adams operations require a positive index.
    #[error("an Adams operation must have positive order")]
    InvalidAdamsOrder,
}

/// A sparse rational expansion in a specified classical basis.
/// Structural equality compares expansions in the same basis; use [`Self::convert`]
/// to compare expressions presented in different bases.
#[derive(Clone, Debug, Eq, PartialEq)]
#[must_use]
pub struct SymmetricFunction {
    basis: SymmetricBasis,
    terms: Expansion,
}

impl SymmetricFunction {
    /// Constructs one indexed basis element.
    ///
    /// # Errors
    /// Rejects malformed partitions or degrees above [`MAX_SYMMETRIC_DEGREE`].
    pub fn basis_element(
        basis: SymmetricBasis,
        partition: &[usize],
    ) -> Result<Self, SymmetricError> {
        partition_degree(partition)?;
        Ok(Self {
            basis,
            terms: Expansion::from([(partition.to_vec(), BigRational::one())]),
        })
    }

    /// Constructs an expansion, adding duplicate terms and omitting zero coefficients.
    ///
    /// # Errors
    /// Rejects malformed or oversized partitions and raw coefficients with zero denominator.
    pub fn from_terms(
        basis: SymmetricBasis,
        terms: impl IntoIterator<Item = (Vec<usize>, BigRational)>,
    ) -> Result<Self, SymmetricError> {
        let mut expansion = Expansion::new();
        for (index, (partition, coefficient)) in terms.into_iter().enumerate() {
            partition_degree(&partition)?;
            let (numerator, denominator) = coefficient.into_raw();
            if denominator.is_zero() {
                return Err(SymmetricError::ZeroDenominator { index });
            }
            add_term(
                &mut expansion,
                partition,
                BigRational::new(numerator, denominator),
            );
        }
        Ok(Self {
            basis,
            terms: expansion,
        })
    }

    /// The basis in which this expansion is stored.
    pub const fn basis(&self) -> SymmetricBasis {
        self.basis
    }

    /// The largest degree of a nonzero term, or zero for the zero expansion.
    pub fn degree(&self) -> usize {
        basis::degree(&self.terms)
    }

    /// Iterates over nonzero terms in lexicographic partition order.
    pub fn terms(&self) -> impl Iterator<Item = (&[usize], &BigRational)> {
        self.terms
            .iter()
            .map(|(index, coefficient)| (index.as_slice(), coefficient))
    }

    /// Returns the coefficient of an index in the stored basis, or zero if absent.
    pub fn coefficient(&self, partition: &[usize]) -> BigRational {
        self.terms
            .get(partition)
            .cloned()
            .unwrap_or_else(BigRational::zero)
    }

    /// Re-expands exactly in another classical basis.
    pub fn convert(&self, target: SymmetricBasis) -> Self {
        Self {
            basis: target,
            terms: self.terms_in(target).into_owned(),
        }
    }

    /// Multiplies two functions and returns the product in the left operand’s basis.
    /// Schur products use the Littlewood–Richardson rule.
    ///
    /// # Errors
    /// Rejects products whose degree exceeds [`MAX_SYMMETRIC_DEGREE`].
    pub fn multiply(&self, other: &Self) -> Result<Self, SymmetricError> {
        check_degree(self.degree() + other.degree())?;
        let work_basis = match self.basis {
            SymmetricBasis::Monomial => SymmetricBasis::PowerSum,
            basis => basis,
        };
        let left = self.terms_in(work_basis);
        let right = other.terms_in(work_basis);
        let terms = if work_basis == SymmetricBasis::Schur {
            multiply_schur(&left, &right)
        } else {
            multiply_indices(&left, &right)
        };
        Ok(Self {
            basis: work_basis,
            terms,
        }
        .convert(self.basis))
    }

    /// The bilinear Hall inner product, with orthogonal power sums of squared norm z_λ.
    pub fn hall_pairing(&self, other: &Self) -> BigRational {
        let left = self.terms_in(SymmetricBasis::PowerSum);
        let right = other.terms_in(SymmetricBasis::PowerSum);
        left.iter()
            .filter_map(|(partition, a)| {
                right
                    .get(partition)
                    .map(|b| a * b * centralizer_order(partition))
            })
            .sum()
    }

    /// Applies the canonical involution ω: exchanges h and e, conjugates Schur
    /// indices, and multiplies p_λ by (−1)^(|λ|−ℓ(λ)). The result uses the input basis.
    pub fn omega(&self) -> Self {
        use SymmetricBasis::{Complete, Elementary, Monomial, PowerSum, Schur};

        let terms = match self.basis {
            Monomial => return self.convert(Schur).omega().convert(Monomial),
            Complete => basis::convert(&self.terms, Elementary, Complete),
            Elementary => basis::convert(&self.terms, Complete, Elementary),
            Schur => self
                .terms
                .iter()
                .map(|(shape, c)| (conjugate(shape), c.clone()))
                .collect(),
            PowerSum => self
                .terms
                .iter()
                .map(|(shape, c)| {
                    let value = if (weight(shape) - shape.len()).is_multiple_of(2) {
                        c.clone()
                    } else {
                        -c
                    };
                    (shape.clone(), value)
                })
                .collect(),
        };
        Self {
            basis: self.basis,
            terms,
        }
    }

    /// Applies the Adams operation ψₖ: pᵢ ↦ pₖᵢ, fixing rational scalars.
    /// The result uses the input basis.
    ///
    /// # Errors
    /// Rejects zero order or an output degree above [`MAX_SYMMETRIC_DEGREE`].
    pub fn adams(&self, order: usize) -> Result<Self, SymmetricError> {
        if order == 0 {
            return Err(SymmetricError::InvalidAdamsOrder);
        }
        check_degree(order.saturating_mul(self.degree()))?;
        let power = self.terms_in(SymmetricBasis::PowerSum);
        let terms = adams_terms(&power, order);
        Ok(Self {
            basis: SymmetricBasis::PowerSum,
            terms,
        }
        .convert(self.basis))
    }

    /// Computes plethysm `self[inner]` in the outer function’s basis.
    /// In particular a Schur outer function gives a Schur expansion.
    ///
    /// # Errors
    /// Rejects an outer-degree times inner-degree bound above [`MAX_SYMMETRIC_DEGREE`].
    pub fn plethysm(&self, inner: &Self) -> Result<Self, SymmetricError> {
        check_degree(self.degree() * inner.degree())?;
        let outer = self.terms_in(SymmetricBasis::PowerSum);
        let inner = inner.terms_in(SymmetricBasis::PowerSum);
        let mut powers = BTreeMap::new();
        let mut terms = Expansion::new();
        for (shape, coefficient) in outer.iter() {
            let mut product = Expansion::from([(Vec::new(), coefficient.clone())]);
            for &order in shape {
                let image = powers
                    .entry(order)
                    .or_insert_with(|| adams_terms(&inner, order));
                product = multiply_indices(&product, image);
            }
            for (index, coefficient) in product {
                add_term(&mut terms, index, coefficient);
            }
        }
        Ok(Self {
            basis: SymmetricBasis::PowerSum,
            terms,
        }
        .convert(self.basis))
    }

    fn terms_in(&self, basis: SymmetricBasis) -> Cow<'_, Expansion> {
        if self.basis == basis {
            Cow::Borrowed(&self.terms)
        } else {
            Cow::Owned(basis::convert(&self.terms, self.basis, basis))
        }
    }
}

/// The coefficient of `s_outer` in `s_left * s_right`, counted by lattice skew tableaux.
/// Valid partitions with incompatible degrees or shapes give zero.
///
/// # Errors
/// Rejects malformed or oversized partitions.
pub fn littlewood_richardson(
    left: &[usize],
    right: &[usize],
    outer: &[usize],
) -> Result<BigInt, SymmetricError> {
    let left_degree = partition_degree(left)?;
    let right_degree = partition_degree(right)?;
    let outer_degree = partition_degree(outer)?;
    if left_degree + right_degree != outer_degree {
        return Ok(BigInt::zero());
    }
    Ok(lattice_count(outer, left, right).into())
}

/// Expands the skew Schur function `s_outer/inner` in the Schur basis.
/// A valid inner shape not contained in the outer shape gives zero.
///
/// # Errors
/// Rejects malformed or oversized partitions.
pub fn skew_schur(outer: &[usize], inner: &[usize]) -> Result<SymmetricFunction, SymmetricError> {
    let outer_degree = partition_degree(outer)?;
    let inner_degree = partition_degree(inner)?;
    let mut terms = Expansion::new();
    if contains(outer, inner) {
        for content in shapes(outer_degree - inner_degree) {
            let multiplicity = lattice_count(outer, inner, &content);
            if multiplicity != 0 {
                terms.insert(content, BigRational::from_integer(multiplicity.into()));
            }
        }
    }
    Ok(SymmetricFunction {
        basis: SymmetricBasis::Schur,
        terms,
    })
}

fn partition_degree(partition: &[usize]) -> Result<usize, SymmetricError> {
    if partition.last() == Some(&0) || partition.windows(2).any(|pair| pair[0] < pair[1]) {
        return Err(SymmetricError::InvalidPartition);
    }
    let degree = partition
        .iter()
        .copied()
        .fold(0usize, usize::saturating_add);
    check_degree(degree)?;
    Ok(degree)
}

fn check_degree(requested: usize) -> Result<(), SymmetricError> {
    if requested > MAX_SYMMETRIC_DEGREE {
        return Err(SymmetricError::DegreeLimitExceeded { requested });
    }
    Ok(())
}

fn multiply_schur(left: &Expansion, right: &Expansion) -> Expansion {
    let mut partitions = BTreeMap::new();
    let mut result = Expansion::new();
    for (first, a) in left {
        for (second, b) in right {
            let degree = weight(first) + weight(second);
            let candidates = partitions.entry(degree).or_insert_with(|| shapes(degree));
            for outer in candidates.iter() {
                let count = lattice_count(outer, first, second);
                if count != 0 {
                    add_term(&mut result, outer.clone(), a * b * BigInt::from(count));
                }
            }
        }
    }
    result
}

fn adams_terms(power_terms: &Expansion, order: usize) -> Expansion {
    power_terms
        .iter()
        .map(|(shape, coefficient)| {
            (
                shape.iter().map(|part| part * order).collect(),
                coefficient.clone(),
            )
        })
        .collect()
}

#[cfg(test)]
mod tests;
