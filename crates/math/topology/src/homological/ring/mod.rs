//! Exact coefficient arithmetic and Smith coordinates for finite free chains.

use num_bigint::{BigInt, Sign};
use num_traits::{One, Zero};
use symrs_algebra::linear::normal_forms::{
    DenseMatrix, SmithForm, integer_smith_form, polynomial_smith_form,
};
use symrs_algebra::rational::univariate::UniPolynomial;

use crate::field::ExactField;
use crate::matrix::{checked_entry_count, matrix, reduction};
use crate::{Result, TopologyError};

/// Coefficient domains supported by finite free chain complexes.
pub trait ChainRing: Copy + Eq + std::fmt::Debug + sealed::Operations<Self::Scalar> {
    type Scalar: Clone + Eq + std::fmt::Debug;
}

/// The integer ring Z.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntegerRing;

/// The polynomial ring Q[x].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PolynomialRing;

impl ChainRing for IntegerRing {
    type Scalar = BigInt;
}

impl ChainRing for PolynomialRing {
    type Scalar = UniPolynomial;
}

impl<F: ExactField> ChainRing for F {
    type Scalar = F::Scalar;
}

mod sealed {
    use super::*;

    pub trait Operations<T>: Copy {
        fn zero(self) -> T;
        fn one(self) -> T;
        fn neg(self, value: &T) -> T;
        fn is_valid(self, _: &T) -> bool {
            true
        }
        fn normalize(self, value: &T) -> T
        where
            T: Clone,
        {
            value.clone()
        }
        fn remainder(self, value: &T, modulus: &T) -> T;
        fn product(self, left: &DenseMatrix<T>, right: &DenseMatrix<T>) -> Result<DenseMatrix<T>>;
        fn smith(self, input: &DenseMatrix<T>) -> Result<SmithForm<T>>;
    }
}

impl sealed::Operations<BigInt> for IntegerRing {
    fn zero(self) -> BigInt {
        BigInt::zero()
    }

    fn one(self) -> BigInt {
        BigInt::one()
    }

    fn neg(self, value: &BigInt) -> BigInt {
        -value
    }

    fn remainder(self, value: &BigInt, modulus: &BigInt) -> BigInt {
        let remainder = value % modulus;
        if remainder.sign() == Sign::Minus {
            remainder + modulus
        } else {
            remainder
        }
    }

    fn product(
        self,
        left: &DenseMatrix<BigInt>,
        right: &DenseMatrix<BigInt>,
    ) -> Result<DenseMatrix<BigInt>> {
        Ok(left.multiply(right)?)
    }

    fn smith(self, input: &DenseMatrix<BigInt>) -> Result<SmithForm<BigInt>> {
        Ok(integer_smith_form(input)?)
    }
}

impl sealed::Operations<UniPolynomial> for PolynomialRing {
    fn zero(self) -> UniPolynomial {
        UniPolynomial::zero()
    }

    fn one(self) -> UniPolynomial {
        UniPolynomial::one()
    }

    fn neg(self, value: &UniPolynomial) -> UniPolynomial {
        -value
    }

    fn remainder(self, value: &UniPolynomial, modulus: &UniPolynomial) -> UniPolynomial {
        value.div_rem(modulus).expect("nonzero invariant factor").1
    }

    fn product(
        self,
        left: &DenseMatrix<UniPolynomial>,
        right: &DenseMatrix<UniPolynomial>,
    ) -> Result<DenseMatrix<UniPolynomial>> {
        Ok(left.multiply(right)?)
    }

    fn is_valid(self, value: &UniPolynomial) -> bool {
        value
            .coefficients()
            .iter()
            .all(|coefficient| !coefficient.denom().is_zero())
    }

    fn normalize(self, value: &UniPolynomial) -> UniPolynomial {
        UniPolynomial::from_coefficients(value.coefficients().iter().map(|coefficient| {
            num_rational::BigRational::new(coefficient.numer().clone(), coefficient.denom().clone())
        }))
    }

    fn smith(self, input: &DenseMatrix<UniPolynomial>) -> Result<SmithForm<UniPolynomial>> {
        Ok(polynomial_smith_form(input)?)
    }
}

impl<F: ExactField> sealed::Operations<F::Scalar> for F {
    fn zero(self) -> F::Scalar {
        ExactField::zero(self)
    }

    fn one(self) -> F::Scalar {
        ExactField::one(self)
    }

    fn neg(self, value: &F::Scalar) -> F::Scalar {
        self.sub(&ExactField::zero(self), value)
    }

    fn normalize(self, value: &F::Scalar) -> F::Scalar {
        ExactField::normalize(self, value)
    }

    fn remainder(self, _: &F::Scalar, _: &F::Scalar) -> F::Scalar {
        ExactField::zero(self)
    }

    fn is_valid(self, value: &F::Scalar) -> bool {
        ExactField::is_valid(self, value)
    }

    fn product(
        self,
        left: &DenseMatrix<F::Scalar>,
        right: &DenseMatrix<F::Scalar>,
    ) -> Result<DenseMatrix<F::Scalar>> {
        reduction::product(self, left, right)
    }

    fn smith(self, input: &DenseMatrix<F::Scalar>) -> Result<SmithForm<F::Scalar>> {
        let (rows, cols) = (input.rows(), input.cols());
        // Validate the right transform before enumerating its columns.
        checked_entry_count::<F::Scalar>(cols, cols)?;
        let width = cols.checked_add(rows).ok_or(TopologyError::SizeOverflow)?;
        let augmented = matrix(rows, width, |r, c| {
            if c < cols {
                input[(r, c)].clone()
            } else if c - cols == r {
                ExactField::one(self)
            } else {
                ExactField::zero(self)
            }
        })?;
        let (reduced, pivots) = reduction::rref(self, augmented)?;
        let rank = pivots.partition_point(|&c| c < cols);
        let order: Vec<_> = pivots[..rank]
            .iter()
            .copied()
            .chain((0..cols).filter(|c| pivots[..rank].binary_search(c).is_err()))
            .collect();
        let diagonal = matrix(rows, cols, |r, c| {
            if r == c && r < rank {
                ExactField::one(self)
            } else {
                ExactField::zero(self)
            }
        })?;
        let left = matrix(rows, rows, |r, c| reduced[(r, cols + c)].clone())?;
        let right = matrix(cols, cols, |r, c| {
            if r == order[c] {
                ExactField::one(self)
            } else if c >= rank
                && let Ok(i) = pivots[..rank].binary_search(&r)
            {
                self.sub(&ExactField::zero(self), &reduced[(i, order[c])])
            } else {
                ExactField::zero(self)
            }
        })?;
        Ok((diagonal, left, right))
    }
}

pub(super) fn checked_normalize<R: ChainRing>(
    ring: R,
    input: &DenseMatrix<R::Scalar>,
) -> Result<DenseMatrix<R::Scalar>> {
    if input.as_slice().iter().any(|entry| !ring.is_valid(entry)) {
        return Err(TopologyError::InvalidCoefficient);
    }
    matrix(input.rows(), input.cols(), |r, c| {
        ring.normalize(&input[(r, c)])
    })
}

pub(super) fn rank<T: PartialEq>(diagonal: &DenseMatrix<T>, zero: &T) -> usize {
    (0..diagonal.rows().min(diagonal.cols()))
        .take_while(|&i| diagonal[(i, i)] != *zero)
        .count()
}

pub(super) fn inverse<R: ChainRing>(
    ring: R,
    basis: &DenseMatrix<R::Scalar>,
) -> Result<DenseMatrix<R::Scalar>> {
    let (_, left, right) = ring.smith(basis)?;
    ring.product(&right, &left)
}

pub(super) fn join<T: Clone>(
    left: &DenseMatrix<T>,
    right: &DenseMatrix<T>,
) -> Result<DenseMatrix<T>> {
    debug_assert_eq!(left.rows(), right.rows());
    let cols = left
        .cols()
        .checked_add(right.cols())
        .ok_or(TopologyError::SizeOverflow)?;
    matrix(left.rows(), cols, |r, c| {
        if c < left.cols() {
            left[(r, c)].clone()
        } else {
            right[(r, c - left.cols())].clone()
        }
    })
}
