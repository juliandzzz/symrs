//! Decomposition of finitely presented modules over Z and Q[x].

use std::collections::BTreeMap;

use num_bigint::{BigInt, BigUint};
use thiserror::Error;

use crate::ntheory::factor_int;
use crate::rational::univariate::UniPolynomial;

use super::integer::smith_integer_with_inverse;
use super::limits::{NormalFormError, NormalFormLimits};
use super::matrix::DenseMatrix;
use super::polynomial::smith_polynomial_with_inverse;
use super::reduction::Euclidean;

/// The cyclic torsion summands and free part of a presented module.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PidModuleDecomposition<T> {
    free_rank: usize,
    invariant_factors: Vec<T>,
    generators: DenseMatrix<T>,
}

impl<T> PidModuleDecomposition<T> {
    /// Number of free summands.
    #[must_use]
    pub const fn free_rank(&self) -> usize {
        self.free_rank
    }

    /// Nonzero, nonunit Smith diagonal entries in divisibility order.
    /// These are positive over Z and monic over Q[x].
    #[must_use]
    pub fn invariant_factors(&self) -> &[T] {
        &self.invariant_factors
    }

    /// Generator columns in the original presentation coordinates.
    /// The torsion generators come first, one per invariant factor in order,
    /// followed by the free generators in Smith basis order. In `S = U M V`,
    /// these are the columns of `U^-1` other than those for the unit entries.
    #[must_use]
    pub const fn generators(&self) -> &DenseMatrix<T> {
        &self.generators
    }
}

/// The invariant-factor and primary cyclic classifications of a finite abelian group.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FiniteAbelianGroupClassification {
    invariant_factors: Vec<BigInt>,
    primary_decomposition: PrimaryCyclicDecomposition,
}

impl FiniteAbelianGroupClassification {
    /// Exact cyclic summand orders greater than one, in divisibility order.
    #[must_use]
    pub fn invariant_factors(&self) -> &[BigInt] {
        &self.invariant_factors
    }

    /// Returns the primary classification, distinguishing certified from probable-prime factors.
    #[must_use]
    pub const fn primary_decomposition(&self) -> &PrimaryCyclicDecomposition {
        &self.primary_decomposition
    }
}

/// The cyclic summand orders grouped by prime base in nondecreasing order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PrimaryCyclicDecomposition {
    /// Every base was proven prime by the integer factorization backend.
    Certified(BTreeMap<BigUint, Vec<BigUint>>),
    /// At least one base exceeds `u64::MAX` and is only a probable prime.
    Tentative(BTreeMap<BigUint, Vec<BigUint>>),
}

/// A presentation could not be classified as a finite abelian group.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum FiniteAbelianGroupError {
    /// An exact Smith reduction could not be completed.
    #[error(transparent)]
    SmithReduction(#[from] NormalFormError),
    /// A positive free rank makes the presented group infinite.
    #[error("presented abelian group is infinite (free rank {free_rank})")]
    InfiniteGroup { free_rank: usize },
}

/// Decomposes the cokernel of an integer presentation with default reduction limits.
/// Rows index generators and columns give relations.
///
/// # Errors
///
/// Returns a [`NormalFormError`] if a required matrix shape overflows or Smith
/// reduction exceeds its limits.
pub fn decompose_integer_module(
    presentation: &DenseMatrix<BigInt>,
) -> Result<PidModuleDecomposition<BigInt>, NormalFormError> {
    decompose_integer_module_with_limits(presentation, NormalFormLimits::default())
}

/// Decomposes the cokernel of an integer presentation with explicit reduction limits.
/// Rows index generators and columns give relations.
///
/// # Errors
///
/// Returns a [`NormalFormError`] if a required matrix shape overflows or Smith
/// reduction exceeds its limits.
pub fn decompose_integer_module_with_limits(
    presentation: &DenseMatrix<BigInt>,
    limits: NormalFormLimits,
) -> Result<PidModuleDecomposition<BigInt>, NormalFormError> {
    let (smith, inverse_left) = smith_integer_with_inverse(presentation, limits)?;
    Ok(decompose_smith(&smith, &inverse_left))
}

/// Decomposes the cokernel of a Q[x] presentation with default reduction limits.
/// Rows index generators and columns give relations.
///
/// # Errors
///
/// Returns a [`NormalFormError`] if a required matrix shape overflows or Smith
/// reduction exceeds its limits.
pub fn decompose_polynomial_module(
    presentation: &DenseMatrix<UniPolynomial>,
) -> Result<PidModuleDecomposition<UniPolynomial>, NormalFormError> {
    decompose_polynomial_module_with_limits(presentation, NormalFormLimits::default())
}

/// Decomposes the cokernel of a Q[x] presentation with explicit reduction limits.
/// Rows index generators and columns give relations.
///
/// # Errors
///
/// Returns a [`NormalFormError`] if a required matrix shape overflows or Smith
/// reduction exceeds its limits.
pub fn decompose_polynomial_module_with_limits(
    presentation: &DenseMatrix<UniPolynomial>,
    limits: NormalFormLimits,
) -> Result<PidModuleDecomposition<UniPolynomial>, NormalFormError> {
    let (smith, inverse_left) = smith_polynomial_with_inverse(presentation, limits)?;
    Ok(decompose_smith(&smith, &inverse_left))
}

/// Classifies a finite abelian group from its integer presentation (columns are relations).
/// The invariant factors are exact. The primary cyclic decomposition inherits
/// the [primality guarantees of `factor_int`](factor_int): bases larger than
/// `u64::MAX` are probable primes only. Factoring may be expensive even when
/// Smith reduction terminates quickly.
///
/// # Errors
///
/// Returns an error if Smith reduction exceeds its default limits or the group is infinite.
pub fn classify_finite_abelian_group(
    presentation: &DenseMatrix<BigInt>,
) -> Result<FiniteAbelianGroupClassification, FiniteAbelianGroupError> {
    classify_finite_abelian_group_with_limits(presentation, NormalFormLimits::default())
}

/// Classifies a finite abelian group with explicit Smith reduction limits.
/// The limits do not bound the subsequent [`factor_int`] calls. See
/// [`classify_finite_abelian_group`] for the primality guarantees.
///
/// # Errors
///
/// Returns an error if Smith reduction exceeds its limits or the group is infinite.
///
/// # Panics
///
/// Panics if a prime exponent exceeds `u32::MAX`, as documented by [`factor_int`].
pub fn classify_finite_abelian_group_with_limits(
    presentation: &DenseMatrix<BigInt>,
    limits: NormalFormLimits,
) -> Result<FiniteAbelianGroupClassification, FiniteAbelianGroupError> {
    let (smith, _) = smith_integer_with_inverse(presentation, limits)?;
    let (rank, invariant_factors) = smith_invariants(&smith);
    if rank != smith.rows() {
        return Err(FiniteAbelianGroupError::InfiniteGroup {
            free_rank: smith.rows() - rank,
        });
    }

    let mut primary_cyclic_orders = BTreeMap::<_, Vec<_>>::new();
    for order in &invariant_factors {
        for (prime, exponent) in factor_int(order.magnitude()) {
            let prime_power = prime.pow(exponent);
            primary_cyclic_orders
                .entry(prime)
                .or_default()
                .push(prime_power);
        }
    }
    let primary_decomposition = if primary_cyclic_orders.keys().all(|prime| prime.bits() <= 64) {
        PrimaryCyclicDecomposition::Certified(primary_cyclic_orders)
    } else {
        PrimaryCyclicDecomposition::Tentative(primary_cyclic_orders)
    };
    Ok(FiniteAbelianGroupClassification {
        invariant_factors,
        primary_decomposition,
    })
}

fn decompose_smith<T: Euclidean + PartialEq>(
    smith: &DenseMatrix<T>,
    inverse_left: &DenseMatrix<T>,
) -> PidModuleDecomposition<T> {
    let (rank, invariant_factors) = smith_invariants(smith);
    let unit_count = rank - invariant_factors.len();
    let generators = DenseMatrix::from_fn(smith.rows(), smith.rows() - unit_count, |row, col| {
        inverse_left[(row, unit_count + col)].clone()
    })
    .expect("a subset of the inverse transform columns fits in its shape");
    PidModuleDecomposition {
        free_rank: smith.rows() - rank,
        invariant_factors,
        generators,
    }
}

fn smith_invariants<T: Euclidean + PartialEq>(smith: &DenseMatrix<T>) -> (usize, Vec<T>) {
    let diagonal = (0..smith.rows().min(smith.cols())).map(|i| &smith[(i, i)]);
    let rank = diagonal
        .clone()
        .take_while(|entry| !entry.is_zero())
        .count();
    let unit = T::one();
    let factors = diagonal
        .take(rank)
        .skip_while(|entry| **entry == unit)
        .cloned()
        .collect();
    (rank, factors)
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;

    use super::*;

    #[test]
    fn pid_integer_cokernel_orders_torsion_before_free_generators() {
        let presentation = integers(4, 4, [1, 0, 0, 0, 2, 4, 0, 0, 0, 8, 12, 0, 0, 0, 36, 0]);
        let result = decompose_integer_module(&presentation).unwrap();
        assert_eq!(result.free_rank(), 1);
        assert_eq!(
            result.invariant_factors(),
            [BigInt::from(4), BigInt::from(12)]
        );
        assert_eq!(
            result.generators(),
            &integers(4, 3, [0, 0, 0, 1, 0, 0, 2, 1, 0, 0, 3, 1])
        );
    }

    #[test]
    fn pid_polynomial_cokernel_uses_inverse_of_monic_normalization() {
        let x = UniPolynomial::monomial(1, rational(1));
        let two = UniPolynomial::constant(rational(2));
        let four = UniPolynomial::constant(rational(4));
        let z = UniPolynomial::zero();
        let two_x = x.mul(&two);
        let four_x = x.mul(&four);
        let presentation = DenseMatrix::new(
            3,
            2,
            vec![
                two.clone(),
                z.clone(),
                four.clone(),
                two_x,
                z.clone(),
                four_x,
            ],
        )
        .unwrap();
        let result = decompose_polynomial_module(&presentation).unwrap();
        assert_eq!(result.free_rank(), 1);
        assert_eq!(result.invariant_factors(), [x]);
        let generators = DenseMatrix::new(
            3,
            2,
            vec![z.clone(), z.clone(), two, z, four, UniPolynomial::one()],
        )
        .unwrap();
        assert_eq!(result.generators(), &generators);
    }

    #[test]
    fn pid_empty_dimensions_and_unit_relations_preserve_generator_shape() {
        let none = decompose_integer_module(&integers(0, 3, [])).unwrap();
        assert_eq!(none.free_rank(), 0);
        assert!(none.invariant_factors().is_empty());
        assert_eq!(none.generators(), &integers(0, 0, []));

        let free = decompose_integer_module(&integers(2, 0, [])).unwrap();
        assert_eq!(free.free_rank(), 2);
        assert!(free.invariant_factors().is_empty());
        assert_eq!(free.generators(), &integers(2, 2, [1, 0, 0, 1]));

        let unit = decompose_integer_module(&integers(1, 1, [-1])).unwrap();
        assert_eq!(unit.free_rank(), 0);
        assert!(unit.invariant_factors().is_empty());
        assert_eq!(unit.generators(), &integers(1, 0, []));
    }

    #[test]
    fn pid_finite_abelian_classification_has_canonical_invariants_and_primary_orders() {
        let result = classify_finite_abelian_group(&integers(2, 2, [4, 0, 0, 6])).unwrap();
        assert_eq!(
            result.invariant_factors(),
            [BigInt::from(2), BigInt::from(12)]
        );
        assert_eq!(
            result.primary_decomposition(),
            &PrimaryCyclicDecomposition::Certified(BTreeMap::from([
                (2_u32.into(), vec![2_u32.into(), 4_u32.into()]),
                (3_u32.into(), vec![3_u32.into()]),
            ]))
        );
    }

    #[test]
    fn pid_finite_abelian_classification_distinguishes_infinite_and_probable_prime_cases() {
        assert_eq!(
            classify_finite_abelian_group(&integers(2, 1, [1, 0])),
            Err(FiniteAbelianGroupError::InfiniteGroup { free_rank: 1 }),
        );
        let prime = (BigUint::from(1_u32) << 89_u32) - 1_u32;
        let presentation = DenseMatrix::new(1, 1, vec![BigInt::from(prime.clone())]).unwrap();
        let result = classify_finite_abelian_group(&presentation).unwrap();
        assert_eq!(result.invariant_factors(), [BigInt::from(prime.clone())]);
        assert_eq!(
            result.primary_decomposition(),
            &PrimaryCyclicDecomposition::Tentative(BTreeMap::from([(prime.clone(), vec![prime])]))
        );
    }

    #[test]
    fn pid_decomposition_passes_reduction_limits_to_smith_backend() {
        let matrix = integers(2, 1, [1, 2]);
        let limits = NormalFormLimits::default().with_max_operations(0);
        assert_eq!(
            decompose_integer_module_with_limits(&matrix, limits),
            Err(NormalFormError::Operations { limit: 0 }),
        );
    }

    fn integers(
        rows: usize,
        cols: usize,
        entries: impl IntoIterator<Item = i32>,
    ) -> DenseMatrix<BigInt> {
        DenseMatrix::new(rows, cols, entries.into_iter().map(BigInt::from).collect()).unwrap()
    }

    fn rational(value: i32) -> BigRational {
        BigRational::from_integer(BigInt::from(value))
    }
}
