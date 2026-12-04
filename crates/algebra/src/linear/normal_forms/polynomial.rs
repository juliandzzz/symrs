use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::One;

use crate::rational::univariate::UniPolynomial;

use super::limits::{NormalFormError, NormalFormLimits};
use super::matrix::DenseMatrix;
use super::reduction::{Axis, Euclidean, HermiteForm, Quotient, Reduction, SmithForm};

/// Computes row Hermite normal form over Q[x]: `H = U * A` with unimodular `U`.
/// Nonzero rows have monic pivots in increasing columns, and the degree of
/// each nonzero entry above a pivot is strictly below that of the pivot.
pub fn polynomial_hermite_form(
    matrix: &DenseMatrix<UniPolynomial>,
) -> Result<HermiteForm<UniPolynomial>, NormalFormError> {
    polynomial_hermite_form_with_limits(matrix, NormalFormLimits::default())
}

/// Computes row Hermite normal form over Q[x] with explicit reduction limits.
pub fn polynomial_hermite_form_with_limits(
    matrix: &DenseMatrix<UniPolynomial>,
    limits: NormalFormLimits,
) -> Result<HermiteForm<UniPolynomial>, NormalFormError> {
    Reduction::hermite(matrix, limits, Axis::Rows)
}

/// Computes Smith normal form over Q[x]: `S = U * A * V` with unimodular `U` and `V`.
/// The nonzero diagonal entries are monic and form a divisibility chain.
pub fn polynomial_smith_form(
    matrix: &DenseMatrix<UniPolynomial>,
) -> Result<SmithForm<UniPolynomial>, NormalFormError> {
    polynomial_smith_form_with_limits(matrix, NormalFormLimits::default())
}

/// Computes Smith normal form over Q[x] with explicit reduction limits.
pub fn polynomial_smith_form_with_limits(
    matrix: &DenseMatrix<UniPolynomial>,
    limits: NormalFormLimits,
) -> Result<SmithForm<UniPolynomial>, NormalFormError> {
    Reduction::smith(matrix, limits)
}

pub(super) fn smith_polynomial_with_inverse(
    matrix: &DenseMatrix<UniPolynomial>,
    limits: NormalFormLimits,
) -> Result<(DenseMatrix<UniPolynomial>, DenseMatrix<UniPolynomial>), NormalFormError> {
    Reduction::smith_with_inverse(matrix, limits)
}

impl Euclidean for UniPolynomial {
    fn one() -> Self {
        Self::one()
    }

    fn is_zero(&self) -> bool {
        self.is_zero()
    }

    fn size_cmp(&self, other: &Self) -> Ordering {
        self.degree().cmp(&other.degree())
    }

    fn quotient(&self, divisor: &Self, _: Quotient) -> Self {
        if let [constant] = divisor.coefficients() {
            return self.scale(&constant.recip());
        }
        self.div_rem(divisor).expect("nonzero pivot").0
    }

    fn is_multiple_of(&self, divisor: &Self) -> bool {
        divisor.degree() == Some(0) || self.div_rem(divisor).expect("nonzero pivot").1.is_zero()
    }

    fn normalizing_unit(&self) -> Option<Self> {
        let leading = self.leading_coefficient().expect("nonzero pivot");
        (!leading.is_one()).then(|| Self::constant(BigRational::one() / leading))
    }

    fn product(&self, other: &Self) -> Self {
        self.mul(other)
    }

    fn negated(&self) -> Self {
        self.neg()
    }

    fn check(&self, limits: NormalFormLimits) -> Result<(), NormalFormError> {
        limits.check_scalar(self.degree().unwrap_or(0), self.coefficient_bits())
    }
}
