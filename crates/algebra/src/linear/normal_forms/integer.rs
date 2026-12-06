use std::cmp::Ordering;

use num_bigint::{BigInt, Sign};
use num_traits::{One, Zero};

use super::limits::{NormalFormError, NormalFormLimits};
use super::matrix::DenseMatrix;
use super::reduction::{Axis, Euclidean, HermiteForm, Quotient, Reduction, SmithForm};

/// Computes row Hermite normal form over Z: `H = U * A` with unimodular `U`.
///
/// Pivots occur in increasing columns and are positive. Entries above a
/// pivot belong to `[0, pivot)`, and any zero rows follow the nonzero rows.
pub fn integer_row_hermite_form(
    matrix: &DenseMatrix<BigInt>,
) -> Result<HermiteForm<BigInt>, NormalFormError> {
    integer_row_hermite_form_with_limits(matrix, NormalFormLimits::default())
}

/// Computes row Hermite normal form over Z with explicit reduction limits.
pub fn integer_row_hermite_form_with_limits(
    matrix: &DenseMatrix<BigInt>,
    limits: NormalFormLimits,
) -> Result<HermiteForm<BigInt>, NormalFormError> {
    Reduction::hermite(matrix, limits, Axis::Rows)
}

/// Computes column Hermite normal form over Z: `H = A * U` with unimodular `U`.
/// The result is the transpose of the row convention applied to `A` transposed.
pub fn integer_column_hermite_form(
    matrix: &DenseMatrix<BigInt>,
) -> Result<HermiteForm<BigInt>, NormalFormError> {
    integer_column_hermite_form_with_limits(matrix, NormalFormLimits::default())
}

/// Computes column Hermite normal form over Z with explicit reduction limits.
pub fn integer_column_hermite_form_with_limits(
    matrix: &DenseMatrix<BigInt>,
    limits: NormalFormLimits,
) -> Result<HermiteForm<BigInt>, NormalFormError> {
    Reduction::hermite(matrix, limits, Axis::Columns)
}

/// Computes Smith normal form over Z: `S = U * A * V` with unimodular `U` and `V`.
/// The nonzero diagonal entries are positive and form a divisibility chain.
pub fn integer_smith_form(
    matrix: &DenseMatrix<BigInt>,
) -> Result<SmithForm<BigInt>, NormalFormError> {
    integer_smith_form_with_limits(matrix, NormalFormLimits::default())
}

/// Computes Smith normal form over Z with explicit reduction limits.
pub fn integer_smith_form_with_limits(
    matrix: &DenseMatrix<BigInt>,
    limits: NormalFormLimits,
) -> Result<SmithForm<BigInt>, NormalFormError> {
    Reduction::smith(matrix, limits)
}

pub(super) fn smith_integer_with_inverse(
    matrix: &DenseMatrix<BigInt>,
    limits: NormalFormLimits,
) -> Result<(DenseMatrix<BigInt>, DenseMatrix<BigInt>), NormalFormError> {
    Reduction::smith_with_inverse(matrix, limits)
}

impl Euclidean for BigInt {
    fn one() -> Self {
        <Self as One>::one()
    }

    fn is_zero(&self) -> bool {
        Zero::is_zero(self)
    }

    fn size_cmp(&self, other: &Self) -> Ordering {
        self.magnitude().cmp(other.magnitude())
    }

    fn quotient(&self, divisor: &Self, kind: Quotient) -> Self {
        if divisor.magnitude().is_one() {
            return if divisor.sign() == Sign::Minus {
                -self
            } else {
                self.clone()
            };
        }
        let mut quotient = self / divisor;
        let remainder = self - &quotient * divisor;
        match kind {
            Quotient::Canonical if remainder.sign() == Sign::Minus => quotient -= 1,
            Quotient::Small if (remainder.magnitude() << 1_u32) > *divisor.magnitude() => {
                if remainder.sign() == divisor.sign() {
                    quotient += 1;
                } else {
                    quotient -= 1;
                }
            }
            _ => {}
        }
        quotient
    }

    fn is_multiple_of(&self, divisor: &Self) -> bool {
        divisor.magnitude().is_one() || Zero::is_zero(&(self % divisor))
    }

    fn normalizing_unit(&self) -> Option<Self> {
        (self.sign() == Sign::Minus).then(|| BigInt::from(-1))
    }

    fn product(&self, other: &Self) -> Self {
        self * other
    }

    fn negated(&self) -> Self {
        -self
    }

    fn check(&self, limits: NormalFormLimits) -> Result<(), NormalFormError> {
        limits.check_scalar(0, self.bits())
    }
}
