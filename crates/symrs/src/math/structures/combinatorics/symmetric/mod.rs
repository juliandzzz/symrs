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
mod expansion;
mod jacobi_trudi;
pub mod macdonald;
pub mod qsym;
mod tableaux;

use std::borrow::Cow;
use std::collections::BTreeMap;

use basis::{centralizer_order, conjugate, shapes, weight};
use expansion::{Expansion, add_term, multiply_indices};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use tableaux::{contains, lattice_count};
use thiserror::Error;

pub use basis::SymmetricBasis;

/// Failure of an exact symmetric-function operation.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum SymmetricError {
    /// The active cancellation scope interrupted the computation.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// The index is not a sequence of positive, nonincreasing parts.
    #[error("a partition must have positive parts in nonincreasing order")]
    InvalidPartition,
    /// An index, total degree or storage layout is not representable.
    #[error("symmetric-function size or degree overflow")]
    SizeOverflow,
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
    /// Rejects malformed partitions or unrepresentable degrees.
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
            crate::check_cancelled()?;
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
    pub fn convert(&self, target: SymmetricBasis) -> Result<Self, SymmetricError> {
        Ok(Self {
            basis: target,
            terms: basis::convert(&self.terms, self.basis, target)?,
        })
    }

    /// Multiplies two functions and returns the product in the left operand’s basis.
    /// Schur products use the Littlewood–Richardson rule.
    ///
    /// # Errors
    /// Rejects products whose total degree overflows.
    pub fn multiply(&self, other: &Self) -> Result<Self, SymmetricError> {
        self.degree()
            .checked_add(other.degree())
            .ok_or(SymmetricError::SizeOverflow)?;
        let work_basis = match self.basis {
            SymmetricBasis::Monomial => SymmetricBasis::PowerSum,
            basis => basis,
        };
        let left = self.terms_in(work_basis)?;
        let right = other.terms_in(work_basis)?;
        let terms = if work_basis == SymmetricBasis::Schur {
            multiply_schur(&left, &right)?
        } else {
            multiply_indices(&left, &right)?
        };
        Self {
            basis: work_basis,
            terms,
        }
        .convert(self.basis)
    }

    /// The bilinear Hall inner product, with orthogonal power sums of squared norm z_λ.
    pub fn hall_pairing(&self, other: &Self) -> Result<BigRational, SymmetricError> {
        use SymmetricBasis::{Complete, Monomial, PowerSum, Schur};
        let dual = matches!(
            (self.basis, other.basis),
            (Schur, Schur) | (Complete, Monomial) | (Monomial, Complete)
        );
        let (left, right) = if dual {
            (Cow::Borrowed(&self.terms), Cow::Borrowed(&other.terms))
        } else {
            (self.terms_in(PowerSum)?, other.terms_in(PowerSum)?)
        };
        let mut sum = BigRational::zero();
        for (partition, a) in left.iter() {
            crate::check_cancelled()?;
            if let Some(b) = right.get(partition) {
                let value = a * b;
                sum += if dual {
                    value
                } else {
                    value * centralizer_order(partition)
                };
            }
        }
        Ok(sum)
    }

    /// Applies the canonical involution ω: exchanges h and e, conjugates Schur
    /// indices, and multiplies p_λ by (−1)^(|λ|−ℓ(λ)). The result uses the input basis.
    pub fn omega(&self) -> Result<Self, SymmetricError> {
        use SymmetricBasis::{Complete, Elementary, Monomial, PowerSum, Schur};
        crate::check_cancelled()?;
        let terms = match self.basis {
            Monomial => return self.convert(Schur)?.omega()?.convert(Monomial),
            Complete => basis::convert(&self.terms, Elementary, Complete)?,
            Elementary => basis::convert(&self.terms, Complete, Elementary)?,
            Schur => self
                .terms
                .iter()
                .map(|(shape, c)| Ok((conjugate(shape)?, c.clone())))
                .collect::<Result<_, SymmetricError>>()?,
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
        Ok(Self {
            basis: self.basis,
            terms,
        })
    }

    /// Applies the Adams operation ψₖ: pᵢ ↦ pₖᵢ, fixing rational scalars.
    /// The result uses the input basis.
    ///
    /// # Errors
    /// Rejects zero order or an unrepresentable output degree.
    pub fn adams(&self, order: usize) -> Result<Self, SymmetricError> {
        if order == 0 {
            return Err(SymmetricError::InvalidAdamsOrder);
        }
        order
            .checked_mul(self.degree())
            .ok_or(SymmetricError::SizeOverflow)?;
        let power = self.terms_in(SymmetricBasis::PowerSum)?;
        let terms = adams_terms(&power, order);
        Self {
            basis: SymmetricBasis::PowerSum,
            terms,
        }
        .convert(self.basis)
    }

    /// Computes plethysm `self[inner]` in the outer function’s basis.
    /// In particular a Schur outer function gives a Schur expansion.
    ///
    /// # Errors
    /// Rejects an unrepresentable product of the outer and inner degrees.
    pub fn plethysm(&self, inner: &Self) -> Result<Self, SymmetricError> {
        self.degree()
            .checked_mul(inner.degree())
            .ok_or(SymmetricError::SizeOverflow)?;
        let outer = self.terms_in(SymmetricBasis::PowerSum)?;
        let inner = inner.terms_in(SymmetricBasis::PowerSum)?;
        let mut powers = BTreeMap::new();
        let mut terms = Expansion::new();
        for (shape, coefficient) in outer.iter() {
            crate::check_cancelled()?;
            let mut product = Expansion::from([(Vec::new(), coefficient.clone())]);
            for &order in shape {
                let image = powers
                    .entry(order)
                    .or_insert_with(|| adams_terms(&inner, order));
                product = multiply_indices(&product, image)?;
            }
            for (index, coefficient) in product {
                add_term(&mut terms, index, coefficient);
            }
        }
        Self {
            basis: SymmetricBasis::PowerSum,
            terms,
        }
        .convert(self.basis)
    }

    fn terms_in(&self, basis: SymmetricBasis) -> Result<Cow<'_, Expansion>, SymmetricError> {
        crate::check_cancelled()?;
        if self.basis == basis {
            Ok(Cow::Borrowed(&self.terms))
        } else {
            Ok(Cow::Owned(basis::convert(&self.terms, self.basis, basis)?))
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
    if left_degree.checked_add(right_degree) != Some(outer_degree) {
        return Ok(BigInt::zero());
    }
    lattice_count(outer, left, right)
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
            crate::check_cancelled()?;
            let multiplicity = lattice_count(outer, inner, &content)?;
            if !multiplicity.is_zero() {
                terms.insert(content, BigRational::from_integer(multiplicity));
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
    crate::check_cancelled()?;
    partition
        .iter()
        .copied()
        .try_fold(0usize, usize::checked_add)
        .ok_or(SymmetricError::SizeOverflow)
}

fn multiply_schur(left: &Expansion, right: &Expansion) -> Result<Expansion, SymmetricError> {
    let mut result = Expansion::new();
    for (first, a) in left {
        for (second, b) in right {
            let degree = weight(first) + weight(second);
            for outer in shapes(degree) {
                crate::check_cancelled()?;
                let count = lattice_count(&outer, first, second)?;
                if !count.is_zero() {
                    add_term(&mut result, outer, a * b * count);
                }
            }
        }
    }
    Ok(result)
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
