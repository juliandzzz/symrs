//! Rational arithmetic with caller-defined work and coefficient-height checks.

use std::cell::RefCell;

use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{FieldContext, MatrixField};

/// Exact rational context that validates intermediate results, not just outputs.
/// Unlike `RationalField`, matrix operations here use direct elimination so
/// callers can bound each rational operation. Inputs are validated by the caller.
pub struct CheckedRational<F> {
    check: RefCell<F>,
}

impl<E, F: FnMut(&BigRational) -> Result<(), E>> CheckedRational<F> {
    /// Use the same callback for sums, differences, products and pivot inverses.
    pub fn new(check: F) -> Self {
        Self {
            check: RefCell::new(check),
        }
    }

    fn checked(&self, value: BigRational) -> Result<BigRational, E> {
        (self.check.borrow_mut())(&value)?;
        Ok(value)
    }
}

impl<E, F: FnMut(&BigRational) -> Result<(), E>> FieldContext<BigRational> for CheckedRational<F> {
    type Error = E;

    fn zero(&self) -> BigRational {
        Zero::zero()
    }

    fn one(&self) -> BigRational {
        One::one()
    }

    fn is_zero(&self, x: &BigRational) -> bool {
        Zero::is_zero(x)
    }

    fn sub(&self, x: &BigRational, y: &BigRational) -> Result<BigRational, E> {
        self.checked(x - y)
    }

    fn add(&self, x: &BigRational, y: &BigRational) -> Result<BigRational, E> {
        self.checked(x + y)
    }

    fn mul(&self, x: &BigRational, y: &BigRational) -> Result<BigRational, E> {
        self.checked(x * y)
    }

    fn neg(&self, x: &BigRational) -> BigRational {
        -x
    }

    fn try_inv(&self, x: &BigRational) -> Option<BigRational> {
        (!Zero::is_zero(x)).then(|| x.recip())
    }

    fn try_inverse(&self, x: &BigRational) -> Result<Option<BigRational>, E> {
        self.try_inv(x).map(|inv| self.checked(inv)).transpose()
    }
}

impl<E, F: FnMut(&BigRational) -> Result<(), E>> MatrixField<BigRational> for CheckedRational<F> {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::{exact_field::FieldError, normal_forms::DenseMatrix};

    #[test]
    fn a_too_tall_intermediate_is_not_a_singular_system() {
        let a = DenseMatrix::new(
            2,
            2,
            [1, 3, 3, 2]
                .map(|x| BigRational::from_integer(x.into()))
                .to_vec(),
        )
        .unwrap();
        let field = CheckedRational::new(|x| {
            if x.numer().bits() > 3 {
                Err("height")
            } else {
                Ok(())
            }
        });
        // The intermediate 3*3 exceeds the budget, even though det(A) = -7 fits.
        assert_eq!(field.determinant(&a), Err(FieldError::Arithmetic("height")));
    }
}
